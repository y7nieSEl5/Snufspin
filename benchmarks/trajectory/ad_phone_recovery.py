"""Recover shortlisted AD paths from calibrated phone projections and measured gap patterns."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from benchmarks.trajectory.ad_representations import (
    BALL_RADIUS_M, MIN_DURATION_S, TARGETS, evaluate, load_sample, metrics, spline_basis, summarize, write_json,
)
from snufspin.calibration import Camera, Intrinsics
from snufspin.court import DOUBLES_WIDTH, LENGTH
from snufspin.flight import _GRAVITY, fit_flight
from snufspin.tracking import BallPoint
from snufspin.video import Video


def read_views(inputs):
    views = {}
    # AD centers its coordinate system at the net. Snufspin uses a court corner.
    offset = np.array([LENGTH / 2, DOUBLES_WIDTH / 2, 0.0])
    for name, data in inputs["cameras"].items():
        if data["distortion"] is not None:
            raise ValueError("this benchmark expects the saved pinhole phone cameras")
        rotation = np.asarray(data["R"])
        camera = Camera(Intrinsics(data["K"]), rotation, data["t"] + rotation @ offset)
        views[name] = camera, data["size_px"]
    return views


def project(camera, points):
    camera_xyz = points @ camera.R.T + camera.t
    depth = camera_xyz[:, 2]
    normalized = camera_xyz[:, :2] / np.maximum(depth[:, None], 0.01)
    K = camera.intrinsics.K
    return normalized * np.diag(K)[:2] + K[:2, 2], depth


def apply_template(shot, count, scenario, templates):
    number = int.from_bytes(sha256(f"{scenario}/{shot}".encode()).digest()[:8], "big")
    template = templates[number % len(templates)]
    keep = np.ones(count, dtype=bool)
    for first, last in template["missing"]:
        length = min(last - first + 1, count)
        if first == 0:
            start = 0
        elif last == template["frames"] - 1:
            start = count - length
        else:
            length = min(length, count - 2)
            relative_center = (first + last) / (2 * (template["frames"] - 1))
            start = round(relative_center * (count - 1) - (length - 1) / 2)
            start = max(1, min(start, count - length - 1))
        keep[start:start + length] = False
    return keep, template["flight"]


def gravity_baseline(times, pixels, keep, camera, size):
    video = Video(Path("ad-phone-projection"), *size, tuple(times))
    points = tuple(BallPoint(int(frame), *pixels[frame], "measured") for frame in np.flatnonzero(keep))
    result = fit_flight(video, camera, points, 0, len(times) - 1)
    if result.track is None:
        return None, result.diagnostics["reason"], None
    first_time = times[result.track.samples[0].frame]
    velocity = np.asarray(result.diagnostics["velocity_at_first_sample_m_s"]) - first_time * _GRAVITY
    origin = (np.asarray(result.diagnostics["position_at_first_sample_m"])
              - first_time * velocity - 0.5 * first_time**2 * _GRAVITY)
    return np.r_[origin, velocity], None, result.diagnostics["jacobian_condition"]


def ray_projectors(camera, pixels):
    rays = np.column_stack((camera.intrinsics.undistort(pixels, normalized=True), np.ones(len(pixels)))) @ camera.R
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return np.eye(3) - rays[:, :, None] * rays[:, None, :]


def launch_seed(camera, times, projectors):
    A = np.concatenate((projectors, times[:, None, None] * projectors), axis=2)
    target = np.einsum("nij,nj->ni", projectors, camera.center - 0.5 * times[:, None] ** 2 * _GRAVITY)
    return np.linalg.lstsq(A.reshape(-1, 6), target.ravel(), rcond=None)[0]


def reprojection_residual(camera, xyz, pixels):
    fitted, depth = project(camera, xyz)
    # Keep a gradient if a trial step moves a point behind the camera.
    return np.r_[(fitted - pixels).ravel(), 200 * np.minimum(depth - 0.01, 0.0)]


def refine_launch(model, times, pixels, camera, initial, duration, beta, anchored, *, loss="linear", f_scale=1.0):
    keep = [0, 1, 3, 4, 5] if anchored else list(range(6))

    def read_state(values):
        launch = np.zeros(6)
        launch[keep] = values
        return launch

    def residual(values):
        launch = read_state(values)
        samples = np.r_[times, duration] if anchored else times
        xyz, _ = evaluate(model, launch, samples, duration, beta)
        if anchored:
            xyz = xyz[:-1] + [0, 0, BALL_RADIUS_M - xyz[-1, 2]]
        return reprojection_residual(camera, xyz, pixels)

    # Wide numerical bounds avoid starting the integrator at unphysical speeds.
    lower = np.array([-100, -100, -100, -100, -100, -100])[keep]
    upper = -lower
    result = least_squares(residual, np.clip(initial[keep], lower + 1e-3, upper - 1e-3),
                           bounds=(lower, upper), x_scale="jac", max_nfev=100, loss=loss, f_scale=f_scale)
    if not result.success:
        return None, "pixel_refinement_did_not_converge", None
    if np.any(result.active_mask):
        return None, "launch_parameter_at_numeric_bound", None
    launch = read_state(result.x)
    if anchored:
        end, _ = evaluate(model, launch, np.array([duration]), duration, beta)
        launch[2] = BALL_RADIUS_M - end[0, 2]
    condition = float(np.linalg.cond(result.jac))
    return launch, None, condition


def recover_anchored_spline(times, pixels, camera, projectors, duration, count, *, loss="linear", f_scale=1.0):
    basis = spline_basis(times, duration, count)
    A = np.einsum("nik,nj->nijk", projectors, basis).reshape(-1, count * 3)
    target = (projectors @ camera.center).ravel() - A[:, -1] * BALL_RADIUS_M
    controls, _, rank, _ = np.linalg.lstsq(A[:, :-1], target, rcond=None)
    if rank != count * 3 - 1:
        return None, "rank_deficient_camera_rays_after_bounce_constraint", None

    def residual(values):
        xyz = basis @ np.r_[values, BALL_RADIUS_M].reshape(count, 3)
        return reprojection_residual(camera, xyz, pixels)

    result = least_squares(residual, controls, x_scale="jac", max_nfev=100, loss=loss, f_scale=f_scale)
    if not result.success:
        return None, "pixel_refinement_did_not_converge", None
    return np.r_[result.x, BALL_RADIUS_M], None, float(np.linalg.cond(result.jac))


def score_fit(model, fit, flight, camera, times, pixels, beta):
    state, reason, condition = fit
    if state is None:
        return {"failure": reason}
    if condition is None or not np.isfinite(condition) or condition > 1e7:
        return {"failure": "ill_conditioned_camera_rays"}
    path, velocity = evaluate(model, state, flight.times, flight.duration, beta)
    if np.any(camera.depth(path) <= 0):
        return {"failure": "full_flight_has_nonpositive_camera_depth"}
    fitted, _ = evaluate(model, state, times, flight.duration, beta)
    projected, _ = project(camera, fitted)
    return {
        **metrics(flight, path, velocity),
        "reprojection_rmse_px": float(np.sqrt(np.mean(np.sum((projected - pixels) ** 2, axis=1)))),
        "below_court": bool(path[:, 2].min() < -0.05),
        "jacobian_condition": condition,
    }


def phone_case(flight, camera, size, times, pixels, visible, mask, template, beta, spline):
    keep = visible & mask
    t, xy = times[keep], pixels[keep]
    names = ("gravity_2d", "drag_2d", "gravity_bounce", "drag_bounce")
    if spline is not None:
        names += (f"{spline}_2d", f"{spline}_bounce")
    if len(t) < 6 or t[-1] - t[0] < MIN_DURATION_S:
        results = {name: {"failure": "insufficient_visible_track"} for name in names}
    else:
        rays = ray_projectors(camera, xy)
        initial = launch_seed(camera, t, rays)
        fits = {
            "gravity_2d": ("gravity", gravity_baseline(times, pixels, keep, camera, size)),
            "drag_2d": ("drag", refine_launch("drag", t, xy, camera, initial, flight.duration, beta, False)),
            "gravity_bounce": ("gravity", refine_launch("gravity", t, xy, camera, initial, flight.duration, beta, True)),
            "drag_bounce": ("drag", refine_launch("drag", t, xy, camera, initial, flight.duration, beta, True)),
        }
        if spline is not None:
            fits[f"{spline}_2d"] = spline, (None, "unobservable_metric_scale", None)
            fits[f"{spline}_bounce"] = spline, recover_anchored_spline(
                t, xy, camera, rays, flight.duration, int(spline.rsplit("_", 1)[-1])
            )
        results = {name: score_fit(model, fit, flight, camera, t, xy, beta) for name, (model, fit) in fits.items()}
    return {
        "template": template,
        "phone_frames": len(times),
        "in_view_frames": int(visible.sum()),
        "masked_frames": int((~mask).sum()),
        "observed_frames": int(keep.sum()),
        "models": results,
    }


def recover_flight(flight, inputs, views, beta, spline):
    times = np.arange(1 + int(flight.times[-1] * inputs["fps"])) / inputs["fps"]
    xyz = np.column_stack([np.interp(times, flight.times, flight.positions[:, i]) for i in range(3)])
    schedules = {"clean": (np.ones(len(times), dtype=bool), None)}
    for scenario, templates in inputs["mask_templates"].items():
        schedules[scenario] = apply_template(flight.shot, len(times), scenario, templates)
    result = {}
    for view, (camera, size) in views.items():
        pixels, depth = project(camera, xyz)
        visible = (depth > 0) & np.all((0 <= pixels) & (pixels < size), axis=1)
        result[view] = {
            scenario: phone_case(flight, camera, size, times, pixels, visible, mask, template, beta, spline)
            for scenario, (mask, template) in schedules.items()
        }
    return {"shot": flight.shot, "views": result}


def summarize_view(rows, clean):
    names = list(rows[0]["models"])
    summary = {}
    for name in names:
        scores = [row["models"][name] for row in rows]
        solved = [score for score in scores if "failure" not in score]
        pairs = [(b, a["models"][name]) for b, a in zip(scores, clean, strict=True)
                 if "failure" not in b and "failure" not in a["models"][name]]
        summary[name] = {
            "solved": len(solved),
            "failures": dict(Counter(score["failure"] for score in scores if "failure" in score)),
            "below_court": sum(score["below_court"] for score in solved),
            "metrics": summarize(solved),
            "reprojection_rmse_px_p50": float(np.median([score["reprojection_rmse_px"] for score in solved]))
            if solved else None,
            "clean_pairs": len(pairs),
            "median_error_change_from_clean": {
                key: float(np.median([b[key] - a[key] for b, a in pairs])) for key in TARGETS
            } if pairs else None,
            "p90_absolute_error_change_from_clean": {
                key: float(np.percentile([abs(b[key] - a[key]) for b, a in pairs], 90)) for key in TARGETS
            } if pairs else None,
        }
    comparable = [name for name in names if summary[name]["solved"]]
    shared = [row["models"] for row in rows if all("failure" not in row["models"][name] for name in comparable)]
    return {
        "trials": len(rows),
        "median_in_view_pct": float(np.median([100 * row["in_view_frames"] / row["phone_frames"] for row in rows])),
        "median_masked_pct": float(np.median([100 * row["masked_frames"] / row["phone_frames"] for row in rows])),
        "models": summary,
        "all_fitted_models_common_count": len(shared),
        "all_fitted_models_common_metrics": {name: summarize([row[name] for row in shared]) for name in comparable},
    }


def run_phone(manifest, oracle_path, inputs_path, workers):
    _, test, dataset = load_sample(manifest)
    oracle = json.loads(oracle_path.read_bytes())
    if dataset != oracle["dataset"] or [f.shot for f in test] != [row["shot"] for row in oracle["per_shot"]["test"]]:
        raise ValueError("phone recovery must use the same held-out flights as the 3D comparison")
    inputs = json.loads(inputs_path.read_bytes())
    views = read_views(inputs)
    recover = partial(recover_flight, inputs=inputs, views=views, beta=oracle["fixed_quadratic_drag_per_m"],
                      spline=oracle["simplest_passing_spline"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(recover, test, chunksize=2))
    summary = {}
    for view in views:
        clean = [row["views"][view]["clean"] for row in rows]
        summary[view] = {
            scenario: summarize_view([row["views"][view][scenario] for row in rows], clean)
            for scenario in ("clean", *inputs["mask_templates"])
        }
    return {
        "dataset": dataset,
        "oracle_results_sha256": sha256(oracle_path.read_bytes()).hexdigest(),
        "phone_inputs_sha256": sha256(inputs_path.read_bytes()).hexdigest(),
        "summary": summary,
        "per_shot": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inputs", type=Path, default=Path("benchmarks/trajectory/ad-phone-inputs.json"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    write_json(args.output, run_phone(args.sample, args.oracle, args.inputs, args.workers))
