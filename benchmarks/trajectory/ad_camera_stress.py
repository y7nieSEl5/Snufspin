"""Compare matched AD phone tracks with estimated calibration, gaps and wrong tracks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from benchmarks.trajectory.ad_phone_recovery import (
    apply_template, launch_seed, project, ray_projectors, read_views, recover_anchored_spline, refine_launch,
    score_fit, summarize_view,
)
from benchmarks.trajectory.ad_representations import MIN_DURATION_S, load_sample, summarize, write_json
from snufspin.calibration import Camera, Intrinsics
from snufspin.court import DOUBLES_WIDTH, LENGTH


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def matched_cameras(base, stress):
    view = stress["view"]
    reference, size = read_views(base)[view]
    data = stress["estimated_camera"]
    if data["video_sha256"] != base["cameras"][view]["video_sha256"] or data["distortion"] is not None:
        raise ValueError("expected a pinhole estimate for the same reference phone")
    rotation = np.asarray(data["R"])
    # First use centered court coordinates, then apply the documented label half-turn.
    translation = np.asarray(data["t"]) + rotation @ np.array([LENGTH / 2, DOUBLES_WIDTH / 2, 0.0])
    if data["court_half_turn"]:
        rotation = rotation @ np.diag([-1., -1., 1.])
    estimate = Camera(Intrinsics(data["K"]), rotation, translation)
    return reference, estimate, size


def replace_with_latch(shot, pixels, keep, size, fps, spec):
    count = round(spec["duration_ms"] * fps / 1000)
    if count <= 0 or count > len(keep):
        return pixels, None
    starts = np.flatnonzero(np.convolve(keep.astype(int), np.ones(count, dtype=int), mode="valid") == count)
    starts = sorted(starts, key=lambda i: sha256(f"{shot}:{i}".encode()).digest())
    scale = np.asarray(size) / spec["size_px"]
    offsets = scale * np.asarray(spec["offsets_px"])
    motion = scale * np.asarray(spec["distractor_motion_px"])
    source = np.linspace(0, 1, len(motion))
    replay = np.column_stack([np.interp(np.linspace(0, 1, count), source, motion[:, axis]) for axis in (0, 1)])
    distances = np.linalg.norm(offsets, axis=1)
    # Shift and reflect an entire distractor track so it fits in the phone frame.
    # Use a magnitude band around the measured offsets, with no hard edge clipping.
    for start in starts:
        target = pixels[start:start + count]
        for reflection in product((1, -1), repeat=2):
            wrong = target[0] + (offsets[0] + replay) * reflection
            errors = np.linalg.norm(wrong - target, axis=1)
            if (np.all((0 <= wrong) & (wrong < size))
                    and errors.min() >= 0.70 * distances.min() and errors.max() <= 1.35 * distances.max()):
                changed = pixels.copy()
                changed[start:start + count] = wrong
                return changed, {
                    "start_frame": int(start),
                    "frames": count,
                    "offsets_px": errors.tolist(),
                }
    return pixels, None


def fit_track(flight, times, pixels, camera, size, beta, controls):
    names = ("drag_2d", "drag_bounce", *(f"spline_{n}_bounce" for n in controls))
    if len(times) < 6 or times[-1] - times[0] < MIN_DURATION_S:
        return {name: {"failure": "insufficient_visible_track"} for name in names}
    rays = ray_projectors(camera, pixels)
    initial = launch_seed(camera, times, rays)
    options = {"loss": "soft_l1", "f_scale": max(3.0, size[0] / 240)}
    fits = {}
    for name, anchored in (("drag_2d", False), ("drag_bounce", True)):
        fit = refine_launch("drag", times, pixels, camera, initial, flight.duration, beta, anchored, **options)
        fits[name] = score_fit("drag", fit, flight, camera, times, pixels, beta)
    for count in controls:
        fit = recover_anchored_spline(times, pixels, camera, rays, flight.duration, count, **options)
        fits[f"spline_{count}_bounce"] = score_fit(f"spline_{count}", fit, flight, camera, times, pixels, beta)
    return fits


def compare_flight(flight, beta, controls, reference, estimate, size, fps, templates, wrong_tracks):
    times = np.arange(1 + int(flight.times[-1] * fps)) / fps
    world = np.column_stack([np.interp(times, flight.times, flight.positions[:, i]) for i in range(3)])
    pixels, depth = project(reference, world)
    visible = (depth > 0) & np.all((0 <= pixels) & (pixels < size), axis=1)
    mask, template = apply_template(flight.shot, len(times), "development", templates)
    cases = {"clean": (pixels, np.ones(len(times), dtype=bool), None, None),
             "gaps": (pixels, mask, template, None)}
    for name, spec in wrong_tracks.items():
        wrong, event = replace_with_latch(flight.shot, pixels, visible & mask, size, fps, spec)
        cases[name] = wrong, mask, template, event

    results = {}
    for name, (observations, present, gap_template, event) in cases.items():
        keep = visible & present
        t, xy = times[keep], observations[keep]
        t.flags.writeable = False
        xy.flags.writeable = False
        results[name] = {
            "phone_frames": len(times),
            "in_view_frames": int(visible.sum()),
            "observed_frames": len(t),
            "masked_frames": int((~present).sum()),
            "gap_template": gap_template,
            "wrong_track": event,
            "models": fit_track(flight, t, xy, estimate, size, beta, controls),
        }
    return {"shot": flight.shot, "scenarios": results}


def summarize_comparison(rows, controls):
    by_scenario = {}
    clean = [row["scenarios"]["clean"] for row in rows]
    anchors = ("drag_bounce", *(f"spline_{count}_bounce" for count in controls))
    for scenario in rows[0]["scenarios"]:
        cases = [row["scenarios"][scenario] for row in rows]
        # Keep attempted coverage for each solver and compare identical successful shots separately.
        summary = summarize_view(cases, clean)
        common = [case["models"] for case in cases if all("failure" not in case["models"][m] for m in anchors)]
        events = [case["wrong_track"] for case in cases if case["wrong_track"] is not None]
        offsets = [value for event in events for value in event["offsets_px"]]
        summary.update({
            "all_anchored_common_count": len(common),
            "all_anchored_common_metrics": {m: summarize([fit[m] for fit in common]) for m in anchors},
            "wrong_track_trials": len(events),
            "wrong_offset_px_min_p50_max": np.percentile(offsets, [0, 50, 100]).tolist() if offsets else None,
        })
        by_scenario[scenario] = summary
    return by_scenario


def run(manifest, oracle_path, supplemental, tail_path, base_path, stress_path, workers):
    development, test, dataset = load_sample(manifest)
    oracle = json.loads(oracle_path.read_bytes())
    tail = json.loads(tail_path.read_bytes())
    base = json.loads(base_path.read_bytes())
    stress = json.loads(stress_path.read_bytes())
    if (dataset != oracle["dataset"] or [f.shot for f in test] != [r["shot"] for r in oracle["per_shot"]["test"]]
            or file_hash(oracle_path) != tail["oracle_sha256"] or file_hash(supplemental) != tail["lob_manifest_sha256"]
            or file_hash(base_path) != stress["base_phone_inputs_sha256"]):
        raise ValueError("comparison inputs do not match the frozen sample, prior results, or masks")
    extra_dev, extra_test, extra = load_sample(supplemental)
    prior_ids = {flight.shot for flight in development + test}
    lobs = [flight for flight in extra_dev + extra_test if flight.shot not in prior_ids]
    if dataset["revision"] != extra["revision"] or len(lobs) != tail["supplemental_lobs"]["all"]["shots"]:
        raise ValueError("supplemental lob cohort mismatch")

    reference, estimate, size = matched_cameras(base, stress)
    controls = tail["camera_spline_controls"]
    compare = partial(compare_flight, beta=oracle["fixed_quadratic_drag_per_m"], controls=controls,
                      reference=reference, estimate=estimate, size=size, fps=base["fps"],
                      templates=base["mask_templates"]["development"], wrong_tracks=stress["wrong_tracks"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        original = list(pool.map(compare, test, chunksize=2))
        supplemental_lobs = list(pool.map(compare, lobs, chunksize=2))
    return {
        "original_dataset": dataset,
        "spline_control_counts": controls,
        "camera_center_difference_m": float(np.linalg.norm(reference.center - estimate.center)),
        "tail_audit_sha256": file_hash(tail_path),
        "stress_inputs_sha256": file_hash(stress_path),
        "summary": {
            "original": summarize_comparison(original, controls),
            "supplemental_lobs": summarize_comparison(supplemental_lobs, controls),
        },
        "per_shot": {"original": original, "supplemental_lobs": supplemental_lobs},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("lob_sample", type=Path)
    parser.add_argument("tail_audit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, default=Path("benchmarks/trajectory/ad-phone-inputs.json"))
    parser.add_argument("--stress", type=Path, default=Path("benchmarks/trajectory/ad-camera-stress-inputs.json"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    write_json(args.output, run(args.sample, args.oracle, args.lob_sample, args.tail_audit, args.base, args.stress,
                                args.workers))
