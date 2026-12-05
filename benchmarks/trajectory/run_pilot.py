"""Run the fixed-gravity CalTennis pilot and apply optional bounce review labels."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from snufspin.calibration import read_calibration
from snufspin.court_commands import import_caltennis
from snufspin.flight import fit_flight
from snufspin.pipeline import MetricPoint, MetricTrack, Shot, summarize_speed
from snufspin.tracking import BallPoint, file_sha256, read_ball_track
from snufspin.video import probe_video


HERE = Path(__file__).resolve().parent
PILOT = Path("outputs/caltennis-pilot")
OUTPUT = Path("outputs/trajectory-pilot")
RADIUS_M = 0.033
ACCELERATION = np.array([0., 0., -9.80665])


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def supplied_camera(video, provenance, output):
    source = Path(provenance["source"])
    parent = Path("data/caltennis/originals") / source.name
    if file_sha256(parent) != provenance["source_sha256"]:
        raise ValueError(f"unexpected CalTennis parent video for {video.path}")
    annotation = Path("data/caltennis/calib") / source.with_suffix(".json").name
    # Match the annotation to the original filename, then bind its unchanged pixel grid to the excerpt.
    calibration = import_caltennis(replace(video, path=parent), annotation, "resize")
    calibration.source.update({
        "parent_video_sha256": provenance["source_sha256"],
        "excerpt_first_source_frame": provenance["first_source_frame"],
    })
    write_json(output, calibration.to_report(video))
    return calibration.camera


def speed_on(video, track, first, last):
    if track is None or last <= first:
        return None
    samples = tuple(point for point in track.samples if first <= point.frame <= last)
    return summarize_speed(video, Shot(first, last), MetricTrack(track.method, samples)).get("average_speed_kmh")


def compare_speed(video, left, right):
    if left.track is None or right.track is None:
        return None
    first = max(left.track.samples[0].frame, right.track.samples[0].frame)
    last = min(left.track.samples[-1].frame, right.track.samples[-1].frame)
    if first >= last:
        return None
    lhs, rhs = (speed_on(video, track, first, last) for track in (left.track, right.track))
    return {"frames": [first, last], "left_kmh": lhs, "right_kmh": rhs, "right_minus_left_kmh": rhs - lhs}


def landing_from_fit(video, camera, points, fit, bounce_frame, label):
    """Fit a descending pre-bounce arc given timing and height, withholding the bounce pixel."""
    report, _ = fit_bounce_arcs(video, camera, points, fit, bounce_frame, label)
    return report


def arc_positions(state, times):
    return state[:3] + times[:, None] * state[3:] + 0.5 * times[:, None] ** 2 * ACCELERATION


def fit_bounce_arcs(video, camera, points, fit, bounce_frame, label=None, *, compare=False):
    """Reuse the landing solver and optionally refit gravity on exactly the same inliers."""
    if fit.track is None:
        return {"status": "unavailable", "reason": "airborne_fit_unresolved"}, {}
    inliers = set(fit.diagnostics["inlier_frames"])
    evidence = [p for p in points if p.frame in inliers and p.frame < bounce_frame]
    bounce_s = video.time_at(bounce_frame)
    times = np.array([video.time_at(p.frame) - bounce_s for p in evidence])
    if len(times) < 6 or times[-1] - times[0] < 0.12:
        return {"status": "unavailable", "reason": "insufficient_pre_bounce_support"}, {}
    pixels = np.array([(p.x_px, p.y_px) for p in evidence])
    first = fit.track.samples[0]
    elapsed = bounce_s - video.time_at(first.frame)
    velocity = np.array(fit.diagnostics["velocity_at_first_sample_m_s"])
    position = np.array([first.x_m, first.y_m, first.z_m])
    bounce_position = position + elapsed * velocity + 0.5 * elapsed**2 * ACCELERATION
    seed = np.r_[bounce_position, velocity + elapsed * ACCELERATION]
    threshold = fit.diagnostics["inlier_threshold_px"]

    def optimize(constrained):
        def state(params):
            return np.insert(params, 2, RADIUS_M) if constrained else params

        def residuals(params):
            xyz = arc_positions(state(params), times)
            front = camera.depth(xyz) > 1e-4
            errors = np.full_like(pixels, video.width, dtype=float)
            errors[front] = camera.project(xyz[front]) - pixels[front]
            return errors.ravel()

        parameters = np.delete(seed, 2) if constrained else seed
        result = least_squares(residuals, parameters, loss="soft_l1", f_scale=threshold / 2,
                               x_scale="jac", max_nfev=100)
        errors = np.linalg.norm(result.fun.reshape(-1, 2), axis=1)
        return result.success, state(result.x), errors

    success, anchored, errors = optimize(constrained=True)
    xyz = arc_positions(anchored, np.array([times[0], 0.0]))
    if not success or anchored[-1] >= 0 or xyz[0, 2] < RADIUS_M or np.any(camera.depth(xyz) <= 0):
        return {"status": "unavailable", "reason": "implausible_bounce_fit"}, {}
    if np.count_nonzero(errors <= threshold) < max(6, 0.6 * len(errors)):
        return {"status": "unavailable", "reason": "insufficient_bounce_fit_inliers"}, {}
    prediction = xyz[-1]
    report = {"status": "available", "xy_m": prediction[:2].tolist(), "pixel": camera.project(prediction).tolist(),
              "median_pre_bounce_reprojection_px": float(np.median(errors))}
    if label is not None:
        origin, direction = camera.pixel_ray((label["x_px"], label["y_px"]))
        if direction[2] < -1e-8:
            reference = origin + (RADIUS_M - origin[2]) / direction[2] * direction
            report["reviewed_xy_m"] = reference[:2].tolist()
            report["reviewed_landing_error_m"] = float(np.linalg.norm(prediction[:2] - reference[:2]))
    if not compare:
        return report, {}

    success, free, _ = optimize(constrained=False)
    frames = [p.frame for p in fit.track.samples]
    sample_times = np.array([video.time_at(frame) - bounce_s for frame in frames])
    free_xyz = arc_positions(free, sample_times)
    if not success or np.any(free_xyz[:, 2] < 0) or np.any(camera.depth(free_xyz) <= 0):
        return {**report, "comparison_reason": "unconstrained_refit_unresolved"}, {}

    tracks = {}
    for name, track_xyz in (("same_inlier_gravity", free_xyz), ("bounce_constrained", arc_positions(anchored, sample_times))):
        tracks[name] = MetricTrack(name, tuple(MetricPoint(frame, *map(float, position))
                                              for frame, position in zip(frames, track_xyz)))
    report["same_inlier_height_at_bounce_m"] = float(free[2])
    return report, tracks


def summarize_fit(video, fit, first, last):
    report = fit.diagnostics.copy()
    report["speed"] = summarize_speed(video, Shot(first, last), fit.track)
    if fit.track is not None:
        report["supported_frames"] = [fit.track.samples[0].frame, fit.track.samples[-1].frame]
    return report


def run_flight(video, cameras, track, flight, review, *, compare_bounce_speed=False):
    contact = flight["contact_frame"]
    bounce = review.get("bounce")
    confirmed = bounce if bounce and bounce["status"] == "confirmed" else None
    if bounce and bounce["status"] not in {"confirmed", "unjudgeable"}:
        raise ValueError(f"unknown review status for {flight['id']}")
    bounce_frame = confirmed["frame"] if confirmed else flight["bounce_frame"]
    if not (0 <= contact and contact + 3 < bounce_frame < len(video.timestamps_s) - 1):
        raise ValueError(f"invalid contact or bounce frame for {flight['id']}")
    if confirmed and not (0 <= confirmed["x_px"] < video.width and 0 <= confirmed["y_px"] < video.height):
        raise ValueError(f"reviewed bounce outside the image for {flight['id']}")
    first, last = contact + 1, bounce_frame - 1
    flagged = set(review.get("incorrect_frames", []))
    if any(not 0 <= frame < len(video.timestamps_s) for frame in flagged):
        raise ValueError(f"invalid flagged frame for {flight['id']}")
    manual = tuple(BallPoint(frame, x, y, "manual") for frame, x, y in flight["manual_centers"])
    raw = tuple(point for point in track if contact <= point.frame <= bounce_frame)
    point_sets = {"wasb": raw, "manual": manual}
    if flagged:
        point_sets["review_filtered_wasb"] = tuple(point for point in raw if point.frame not in flagged)
    result = {
        "contact_frame": contact, "bounce_frame": bounce_frame, "fit_frames": [first, last],
        "bounce_review": review.get("bounce"), "incorrect_frames": sorted(flagged),
        "observations": {}, "camera_speed_comparison": {}, "manual_speed_comparison": {},
    }
    fits = {}
    mid = (first + last) // 2
    for name, camera in cameras.items():
        fits[name] = {}
        reports = {}
        for source, points in point_sets.items():
            fit = fit_flight(video, camera, points, first, last)
            fits[name][source] = fit
            reports[source] = summarize_fit(video, fit, first, last)
            if not bounce or bounce["status"] != "unjudgeable":
                landing, arcs = fit_bounce_arcs(video, camera, points, fit, bounce_frame, confirmed,
                                               compare=compare_bounce_speed and confirmed is not None)
                reports[source]["landing_at_marked_time"] = landing
                if compare_bounce_speed and confirmed is not None:
                    if arcs:
                        frames = [p.frame for p in fit.track.samples]
                        speeds = {name: speed_on(video, arc, frames[0], frames[-1]) for name, arc in arcs.items()}
                        speeds["existing_gravity"] = reports[source]["speed"]["average_speed_kmh"]
                        reports[source]["bounce_speed_comparison"] = {
                            "status": "available", "frames": [frames[0], frames[-1]], "speeds_kmh": speeds,
                            "constrained_minus_same_inlier_kmh": speeds["bounce_constrained"] - speeds["same_inlier_gravity"],
                        }
                    else:
                        reports[source]["bounce_speed_comparison"] = {
                            "status": "unavailable", "reason": landing.get("comparison_reason", landing.get("reason")),
                        }
        reports["wasb_sensitivity"] = {}
        for label, a, b, points in (
            ("contact_earlier", first - 1, last, raw), ("contact_later", first + 1, last, raw),
            ("bounce_earlier", first, last - 1, raw), ("bounce_later", first, last + 1, raw),
            ("drop_middle_5", first, last, tuple(p for p in raw if abs(p.frame - mid) > 2)),
        ):
            variant = fit_flight(video, camera, points, a, b)
            summary = summarize_fit(video, variant, a, b)
            reports["wasb_sensitivity"][label] = {
                key: summary[key] for key in ("status", "reason", "speed", "supported_frames") if key in summary
            }
            reports["wasb_sensitivity"][label]["common_span"] = compare_speed(video, fits[name]["wasb"], variant)
        result["observations"][name] = reports
        result["manual_speed_comparison"][name] = compare_speed(video, fits[name]["wasb"], fits[name]["manual"])
    if "estimated" in fits:
        for source in point_sets:
            result["camera_speed_comparison"][source] = compare_speed(video, fits["supplied"][source], fits["estimated"][source])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "pilot-flights.json")
    parser.add_argument("--review", type=Path)
    parser.add_argument("--bounce-speed", action="store_true", help="compare both arcs on reviewed flights")
    args = parser.parse_args()
    if args.bounce_speed and args.review is None:
        parser.error("--bounce-speed requires --review")
    manifest = read_json(args.manifest)
    review = read_json(args.review) if args.review else {"version": 1, "flights": {}}
    flight_ids = {flight["id"] for clip in manifest.values() for flight in clip["flights"]}
    if review["version"] != 1 or not set(review["flights"]).issubset(flight_ids):
        raise ValueError("review schema or flight IDs do not match the pilot")
    report = {}
    for slug, clip in manifest.items():
        root, out = PILOT / slug, OUTPUT / slug
        provenance = read_json(root / "provenance.json")
        video = probe_video(root / "clean.mp4")
        track_path = root / "track.json"
        track_report = read_json(track_path)
        if (track_report["video_sha256"] != provenance["clip_sha256"]
                or file_sha256(track_path) != clip["track_sha256"]):
            raise ValueError(f"pilot track or excerpt provenance mismatch for {slug}")
        points = read_ball_track(video, track_report)
        estimate = read_calibration(video, read_json(out / "estimated.camera.json"))
        if estimate.camera is None:
            raise ValueError(f"automatic calibration for {slug} has no full camera")
        cameras = {"supplied": supplied_camera(video, provenance, out / "supplied.camera.json"),
                   "estimated": estimate.camera}
        report[slug] = {"role": clip["role"], "video_sha256": track_report["video_sha256"], "flights": {}}
        for flight in clip["flights"]:
            identifier = flight["id"]
            run = run_flight(video, cameras, points, flight, review["flights"].get(identifier, {}),
                             compare_bounce_speed=args.bounce_speed)
            report[slug]["flights"][identifier] = run
            print(slug, identifier, {name: {source: methods[source]["status"] for source in ("wasb", "manual")}
                                     for name, methods in run["observations"].items()}, flush=True)
    filename = "reviewed-results.json" if args.review else "results.json"
    if args.bounce_speed:
        filename = "bounce-speed-results.json"
    write_json(OUTPUT / filename, report)


if __name__ == "__main__":
    main()
