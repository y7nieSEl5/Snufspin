"""Score Rust inference and matched direct-fit baselines on cached stereo marks."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.trajectory.ad_phone_recovery import launch_seed, ray_projectors, refine_launch
from benchmarks.trajectory.ad_representations import drag_motion, write_json
from benchmarks.trajectory.export_shot_model import DRAG
from benchmarks.trajectory.run_stereo import average_speed, score_track
from snufspin.calibration import Camera, Intrinsics
from snufspin.flight import fit_flight
from snufspin.tracking import BallPoint
from snufspin.video import Video


def read_json(path):
    return json.loads(path.read_bytes())


def baselines(shot, frames):
    optics = shot["camera"]
    rotation = np.asarray(optics["world_to_camera"])
    matrix = np.diag([*optics["focal_px"], 1])
    matrix[:2, 2] = optics["principal_px"]
    camera = Camera(Intrinsics(matrix), rotation, -rotation @ optics["position_m"])
    timeline = {frame["frame"]: frame["time_s"] for frame in shot["score_frames"]}
    first = min(timeline)
    times = tuple(timeline[i] for i in range(first, max(timeline) + 1))
    video = Video(Path("cached_primary_wasb"), *map(int, optics["image_size_px"]), times)
    if len(shot["detections"]) < 2:
        unavailable = {"unavailable": "insufficient WASB detections"}
        return {"direct_gravity": unavailable, "direct_drag": unavailable}
    by_time = {round(time, 7): frame for frame, time in timeline.items()}
    pixels = np.array([point["pixel"] for point in shot["detections"]])
    observed = np.array([point["time_s"] for point in shot["detections"]])
    points = tuple(BallPoint(by_time[round(time, 7)] - first, *pixel, "measured")
                   for time, pixel in zip(observed, pixels))
    gravity = fit_flight(video, camera, points, 1, len(times) - 2)
    if gravity.track is None:
        gravity_result = {"unavailable": gravity.diagnostics["reason"]}
    else:
        gravity_result = {first + p.frame: [p.x_m, p.y_m, p.z_m] for p in gravity.track.samples}
    seed = launch_seed(camera, observed, ray_projectors(camera, pixels))
    launch, failure, condition = refine_launch("drag", observed, pixels, camera, seed, shot["duration_s"], DRAG,
                                              False, loss="soft_l1", f_scale=max(3, video.width / 240))
    covered = [frame for frame in frames if observed[0] <= timeline[frame] <= observed[-1]]
    if launch is None:
        drag_result = {"unavailable": failure}
    elif not np.isfinite(condition) or condition > 1e7 or len(covered) < 2:
        drag_result = {"unavailable": "ill-conditioned solution or insufficient reference coverage"}
    else:
        path, _ = drag_motion(launch, np.array([timeline[frame] for frame in covered]), DRAG)
        drag_result = dict(zip(covered, path)) if np.all(camera.depth(path) > 0) else {"unavailable": "nonpositive depth"}
    return {"direct_gravity": gravity_result, "direct_drag": drag_result}


def audit(reference, inputs, predictions):
    shots = {}
    for name, truth in read_json(reference)["shots"].items():
        shot = read_json(inputs / f"{name}-input.json")
        frames = [sample["primary_frame"] for sample in truth["reference"]]
        scores = baselines(shot, frames)
        for model in sorted(predictions.iterdir()):
            predicted = read_json(model / f"{name}.json")
            metric = predicted["metric_track"]
            if reason := metric.get("unresolved_reason"):
                scores[model.name] = {"unavailable": reason}
                continue
            ray_spline = metric["method"] == "burn_ray_spline_6"
            scores[model.name] = {
                p["frame"]: [p[axis] for axis in ("x_m", "y_m", "z_m")]
                for p in metric["samples"]
                if ray_spline or shot["detections"][0]["time_s"] <= p["time_s"] <= shot["detections"][-1]["time_s"]
            }
        ready = {key: value for key, value in scores.items() if "unavailable" not in value}
        out = {key: {"unavailable": value["unavailable"]} for key, value in scores.items() if key not in ready}
        shared = [row for row in truth["reference"]
                  if ready and all(row["primary_frame"] in model for model in ready.values())]
        if len(shared) < 3:
            for key, track in ready.items():
                out[key] = {"unavailable": "fewer than three shared stereo timestamps",
                            "reference_frames_covered": sum(frame in track for frame in frames)}
            shots[name] = {"reference_speed_kmh": None, "shared_frames": [row["primary_frame"] for row in shared],
                           "reference_frames": len(frames), "fits": out, "input_detections": len(shot["detections"])}
            continue
        xyz = np.array([row["xyz_m"] for row in shared])
        times = np.array([row["time_s"] for row in shared])
        shared_frames = [row["primary_frame"] for row in shared]
        speed = average_speed(xyz, times)
        for key, track in ready.items():
            score = score_track(track, shared_frames, xyz, times, speed)
            out[key] = {k: score[k] for k in ("position_rmse_m", "average_speed_kmh", "absolute_speed_error_kmh")}
            out[key]["reference_frames_covered"] = sum(frame in track for frame in frames)
        shots[name] = {"reference_speed_kmh": speed, "shared_frames": shared_frames, "reference_frames": len(frames),
                       "fits": out, "input_detections": len(shot["detections"])}
    return shots


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stereo_reference", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, audit(args.stereo_reference, args.inputs, args.predictions))
