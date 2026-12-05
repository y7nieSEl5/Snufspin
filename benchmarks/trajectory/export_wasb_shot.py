"""Translate cached Snufspin WASB and camera sidecars into the Rust shot input."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.trajectory.ad_representations import write_json
from snufspin.calibration import Camera, Intrinsics


def export(track, calibration, start, end, context_start=None, preceding_bounce=None, toss=None):
    if calibration["video_sha256"] != track["video_sha256"]:
        raise ValueError("camera and track must refer to the same video")
    if any(track[key] != calibration[key] for key in ("width", "height", "frame_count")):
        raise ValueError("camera and track frame metadata differ")
    times = track["timestamps_s"]
    if not 0 <= start < end < len(times) or (context_start is not None and not 0 <= context_start < start):
        raise ValueError("invalid shot or pre-contact frame range")
    encoded = calibration["camera"]
    intrinsics = Intrinsics(encoded["K"], encoded["distortion"])
    camera = Camera(intrinsics, encoded["R"], encoded["t"])
    by_frame = {sample["frame"]: sample for sample in track["ball_track"] if sample["provenance"] == "measured"}
    size = np.array([track["width"], track["height"]])
    origin = times[start]

    def detections(first, last):
        result = []
        for frame in range(first, last + 1):
            if frame in by_frame:
                point = by_frame[frame]
                xy = intrinsics.undistort([[point["x_px"], point["y_px"]]])[0]
                if np.all((0 <= xy) & (xy < size)):
                    result.append({"time_s": times[frame] - origin, "pixel": xy.tolist()})
        return result

    context = None
    if context_start is not None or preceding_bounce is not None or toss is not None:
        context = {
            "detections": [] if context_start is None else detections(context_start, start - 1),
            "preceding_bounce": preceding_bounce,
            "toss": toss,
        }
    measured = detections(start + 1, end - 1)
    if not measured:
        raise ValueError("no measured WASB observations in this shot")
    return {
        "duration_s": times[end] - origin,
        "camera": {
            "position_m": camera.center.tolist(),
            "world_to_camera": camera.R.tolist(),
            "focal_px": np.diag(intrinsics.K)[:2].tolist(),
            "principal_px": intrinsics.K[:2, 2].tolist(),
            "image_size_px": size.tolist(),
        },
        "detections": measured,
        "pre_contact": context,
        "score_frames": [{"frame": frame, "time_s": times[frame] - origin} for frame in range(start, end + 1)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("first_frame", type=int)
    parser.add_argument("last_frame", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--context-start", type=int)
    parser.add_argument("--preceding-bounce", action=argparse.BooleanOptionalAction)
    parser.add_argument("--toss", action=argparse.BooleanOptionalAction)
    args = parser.parse_args()
    write_json(args.output, export(json.loads(args.track.read_bytes()), json.loads(args.calibration.read_bytes()),
                                   args.first_frame, args.last_frame, args.context_start, args.preceding_bounce, args.toss))
