"""Score a single-view flight on withheld, time-aligned CalTennis stereo marks."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from snufspin.calibration import Camera, Intrinsics, read_calibration
from snufspin.court import DOUBLES_WIDTH, LENGTH
from snufspin.flight import fit_flight
from snufspin.tracking import BallPoint, file_sha256, read_ball_track
from snufspin.video import probe_video

from .run_pilot import HERE, OUTPUT, PILOT, fit_bounce_arcs, read_json, write_json


def triangulate(cameras, pixels):
    """Seed with the midpoint of closest points on the rays, then minimize pixel error."""
    (c0, d0), (c1, d1) = (camera.pixel_ray(pixel) for camera, pixel in zip(cameras, pixels))
    angle = float(np.degrees(np.arccos(np.clip(abs(d0 @ d1), 0, 1))))
    if angle < 8:
        return None, {"reason": "ray_angle_below_8_deg", "ray_angle_deg": angle}
    distance, *_ = np.linalg.lstsq(np.column_stack((d0, -d1)), c1 - c0, rcond=None)
    p0, p1 = c0 + distance[0] * d0, c1 + distance[1] * d1
    seed = (p0 + p1) / 2
    if np.any(distance <= 0):
        return None, {"reason": "point_behind_camera", "ray_angle_deg": angle}

    def residual(xyz):
        return np.concatenate([camera.project(xyz) - pixel if camera.depth(xyz) > 0 else np.full(2, 1e5)
                               for camera, pixel in zip(cameras, pixels)])

    fit = least_squares(residual, seed, max_nfev=40)
    reprojection = np.linalg.norm(fit.fun.reshape(2, 2), axis=1)
    details = {"ray_angle_deg": angle, "ray_gap_m": float(np.linalg.norm(p0 - p1)),
               "reprojection_px": reprojection.tolist()}
    if not fit.success or any(camera.depth(fit.x) <= 0 for camera in cameras):
        return None, {**details, "reason": "triangulation_failed"}
    if max(reprojection) > 8:
        return None, {**details, "reason": "reprojection_above_8_px"}
    if fit.x[2] < -0.10:
        return None, {**details, "reason": "point_below_court"}
    return fit.x, details


def align_stereo(video, initial_pts, secondary_pts, events):
    reports = []
    for event in events:
        row = dict(event)
        if row["secondary_frame"] is not None and row["primary_frame"] is not None:
            a = initial_pts + video.time_at(row["primary_frame"])
            b = secondary_pts[row["secondary_frame"]]
            row.update(primary_pts_s=a, secondary_pts_s=b, secondary_minus_primary_s=b - a)
        reports.append(row)
    offsets = [r["secondary_minus_primary_s"] for r in reports if r["use_for_sync"]]
    if not offsets:
        raise ValueError("no visually matched sync events in the manifest")
    offset = float(np.median(offsets))
    for row in reports:
        if "secondary_minus_primary_s" in row:
            row["residual_ms"] = 1000 * (row["secondary_minus_primary_s"] - offset)
    return offset, reports


def secondary_pixel(t, marks, pts):
    clocks = np.array([pts[row[0]] for row in marks])
    after = int(np.searchsorted(clocks, t))
    if after < len(marks) and abs(clocks[after] - t) < 2e-6:
        return np.array(marks[after][1:]), [marks[after][0]]
    if after and abs(clocks[after - 1] - t) < 2e-6:
        return np.array(marks[after - 1][1:]), [marks[after - 1][0]]
    if after == 0 or after == len(marks) or marks[after][0] != marks[after - 1][0] + 1:
        return None, []
    weight = (t - clocks[after - 1]) / (clocks[after] - clocks[after - 1])
    pixel = (1 - weight) * np.array(marks[after - 1][1:]) + weight * np.array(marks[after][1:])
    return pixel, [marks[after - 1][0], marks[after][0]]


def average_speed(xyz, times):
    return float(3.6 * np.sum(np.linalg.norm(np.diff(xyz, axis=0), axis=1)) / (times[-1] - times[0]))


def matched_track(track, flip):
    xyz = np.array([(p.x_m, p.y_m, p.z_m) for p in track.samples])
    if flip:
        xyz = xyz * [-1., -1., 1.] + [LENGTH, DOUBLES_WIDTH, 0.]
    return dict(zip((p.frame for p in track.samples), xyz))


def fit_primary(video, cameras, flight, wasb, flags, *, confirmed_bounce=None):
    contact, bounce = flight["contact_frame"], flight["bounce_frame"]
    raw = tuple(p for p in wasb if contact < p.frame < bounce and p.frame not in flags)
    hand = tuple(BallPoint(frame, x, y, "manual") for frame, x, y in flight["manual_centers"])
    diagnostics, tracks, pairs = {}, {}, {}
    court_size = np.array([LENGTH, DOUBLES_WIDTH, 0.])
    rotation = np.array([-1., -1., 1.])
    supplied_center = cameras["supplied"].center
    for camera_name, camera in cameras.items():
        flip = np.linalg.norm(camera.center * rotation + court_size - supplied_center) < np.linalg.norm(camera.center - supplied_center)
        for set_name, points in (("wasb", raw), ("hand_picked", hand)):
            key = f"{camera_name}_{set_name}"
            fit = fit_flight(video, camera, points, contact + 1, bounce - 1)
            if confirmed_bounce is not None:
                landing, arcs = fit_bounce_arcs(video, camera, points, fit, confirmed_bounce, compare=True)
                pairs[key] = (landing, {name: matched_track(arc, flip) for name, arc in arcs.items()})
            if fit.track is None:
                diagnostics[key] = {"status": "unresolved", "reason": fit.diagnostics["reason"]}
                continue
            tracks[key] = matched_track(fit.track, flip)
            diagnostics[key] = {"status": "accepted", "court_symmetry_rotated": bool(flip)}
    return diagnostics, tracks, pairs


def score_track(track, frames, truth, time, speed):
    predicted = np.array([track[frame] for frame in frames])
    errors = np.linalg.norm(predicted - truth, axis=1)
    estimate = average_speed(predicted, time)
    return {"position_rmse_m": float(np.sqrt(np.mean(errors**2))),
            "position_median_m": float(np.median(errors)), "position_errors_m": errors.tolist(),
            "position_bias_xyz_m": np.mean(predicted - truth, axis=0).tolist(), "predicted_xyz_m": predicted.tolist(),
            "average_speed_kmh": estimate, "signed_speed_error_kmh": estimate - speed,
            "absolute_speed_error_kmh": abs(estimate - speed)}


def score_shot(video, primary_pts, secondary_pts, offset, cameras, shot, flight, fits, tracks, pairs):
    contact, bounce = flight["contact_frame"], flight["bounce_frame"]
    if not all(contact < frame < bounce for frame, *_ in shot["primary_marks"]):
        raise ValueError(f"reference marks must fall strictly between contact and bounce for {shot['id']}")
    if {frame for frame, *_ in flight["manual_centers"]} & {frame for frame, *_ in shot["primary_marks"]}:
        raise ValueError(f"reference marks overlap hand-picked fitter inputs for {shot['id']}")
    reference, rejected = [], []
    for frame, x, y in shot["primary_marks"]:
        time = video.time_at(frame)
        pixel, secondary_frames = secondary_pixel(primary_pts + time + offset, shot["secondary_marks"], secondary_pts)
        if pixel is None:
            rejected.append({"primary_frame": frame, "reason": "no_adjacent_secondary_marks"})
            continue
        xyz, diagnostics = triangulate(cameras, ((x, y), pixel))
        sample = {"primary_frame": frame, "time_s": time, "primary_pixel": [x, y],
                  "secondary_frames": secondary_frames, "secondary_pixel": pixel.tolist(), **diagnostics}
        if xyz is None:
            rejected.append(sample)
        else:
            reference.append({**sample, "xyz_m": xyz.tolist()})
    metrics = {key: value.copy() for key, value in fits.items()}
    shared = [r for r in reference if all(r["primary_frame"] in track for track in tracks.values())]
    report = {"reference": reference, "rejected": rejected, "fits": metrics,
              "shared_frames": [r["primary_frame"] for r in shared]}
    if len(shared) < 3 or not tracks:
        return {**report, "status": "insufficient_common_support"}
    truth = np.array([r["xyz_m"] for r in shared])
    time = np.array([r["time_s"] for r in shared])
    speed = average_speed(truth, time)
    frames = report["shared_frames"]
    for key, track in tracks.items():
        metrics[key].update(score_track(track, frames, truth, time, speed))
    if pairs:
        report["bounce_speed_comparison"] = {}
        for key, (landing, arcs) in pairs.items():
            if not arcs:
                result = {"status": "unavailable", "reason": landing.get("comparison_reason", landing.get("reason"))}
            else:
                result = {"status": "scored", "same_inlier_height_at_bounce_m": landing["same_inlier_height_at_bounce_m"],
                          **{name: score_track(arc, frames, truth, time, speed) for name, arc in arcs.items()}}
            report["bounce_speed_comparison"][key] = result
    return {**report, "status": "scored", "interval_s": time[[0, -1]].tolist(), "reference_speed_kmh": speed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("marks", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bounce-speed", action="store_true", help="score both arcs on the same stereo samples")
    args = parser.parse_args()
    marks = read_json(args.marks)
    slug = marks["pilot"]
    root = PILOT / slug
    video = probe_video(root / "clean.mp4")
    ball_track = read_ball_track(video, read_json(root / "track.json"))
    provenance = read_json(root / "provenance.json")
    initial_pts = provenance["source_timestamps_s"][0]
    primary_cameras = {key: read_calibration(video, read_json(OUTPUT / slug / f"{key}.camera.json")).camera
                       for key in ("supplied", "estimated")}
    source = Path("data/caltennis/originals") / marks["secondary_video"]
    if file_sha256(source) != marks["secondary_sha256"]:
        raise ValueError("secondary video does not match the marked frames")
    calibration = marks["secondary_calibration"]["camera"]
    secondary = Camera(Intrinsics(calibration["K"], calibration["distortion"]), calibration["R"], calibration["t"])
    pts = {int(frame): pts for frame, pts in marks["secondary_timestamps_s"].items()}
    offset, events = align_stereo(video, initial_pts, pts, marks["events"])
    manifest = {r["id"]: r for r in read_json(HERE / "pilot-flights.json")[slug]["flights"]}
    review = read_json(HERE / "pilot-review.json")["flights"]
    report = {"pilot": slug, "secondary_minus_primary_s": offset, "events": events, "shots": {}}
    for shot in marks["shots"]:
        identifier = shot["id"]
        flight = manifest[identifier]
        annotations = review.get(identifier, {})
        flags = set(annotations.get("incorrect_frames", []))
        bounce = annotations.get("bounce", {})
        confirmed = bounce["frame"] if args.bounce_speed and bounce.get("status") == "confirmed" else None
        if confirmed is not None:
            flight = {**flight, "bounce_frame": confirmed}
        fits, tracks, pairs = fit_primary(video, primary_cameras, flight, ball_track, flags, confirmed_bounce=confirmed)
        cameras = (primary_cameras["supplied"], secondary)
        evaluated = score_shot(video, initial_pts, pts, offset, cameras, shot, flight, fits, tracks, pairs)
        timing_variants = {"0": evaluated}
        for milliseconds in (-8.3, 8.3):
            timing_variants[str(milliseconds)] = score_shot(video, initial_pts, pts, offset + milliseconds / 1000,
                                                            cameras, shot, flight, fits, tracks, pairs)
        frames = set.intersection(*(set(run["shared_frames"]) for run in timing_variants.values()))
        if len(frames) >= 3:
            for run in timing_variants.values():
                points = [row for row in run["reference"] if row["primary_frame"] in frames]
                run["sync_common_speed_kmh"] = average_speed(np.array([p["xyz_m"] for p in points]),
                                                             np.array([p["time_s"] for p in points]))
            evaluated["sync_common_frames"] = sorted(frames)
        evaluated["sync_sensitivity"] = {key: run for key, run in timing_variants.items() if key != "0"}
        report["shots"][identifier] = evaluated
    write_json(args.output, report)


if __name__ == "__main__":
    main()
