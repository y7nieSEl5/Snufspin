"""Rectify a normalized simple-radial clip before any rally detections."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from snufspin.calibration import Calibration, Camera, CourtMapping, Intrinsics, read_calibration
from snufspin.video import probe_video


def lens_filter(lens, width, height):
    """Convert OpenCV's focal-normalized radius to FFmpeg's half-diagonal units."""
    d = lens.distortion
    fx, fy = lens.K[0, 0], lens.K[1, 1]
    if d is None or np.any(d[1:]) or not np.isclose(fx, fy, rtol=1e-4):
        raise ValueError("Replay rectification requires square pixels and a single radial coefficient")
    cx, cy = lens.K[:2, 2] / [width, height]
    k1 = d[0] * (width**2 + height**2) / (4 * fx * fy)
    if abs(k1) > 1:
        raise ValueError("Radial coefficient exceeds the FFmpeg lens correction range")
    return f"lenscorrection=cx={cx}:cy={cy}:k1={k1}:i=bilinear"


def rectify(folder):
    video = probe_video(folder / "distorted.mp4")
    report = json.loads((folder / "distorted.json").read_text())
    camera = read_calibration(video, report).camera
    if camera is None:
        raise ValueError("Rally replay requires a full camera")
    transform = lens_filter(camera.intrinsics, video.width, video.height)
    path = folder / "clip.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(video.path),
        "-map", "0:v:0", "-map", "0:a:0?", "-vf", transform,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-threads", "4",
        "-bf", "0", "-g", "15", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
        "-c:a", "copy", str(path),
    ], check=True)
    target = probe_video(path)
    if ((video.width, video.height) != (target.width, target.height)
            or len(video.timestamps_s) != len(target.timestamps_s)
            or not np.allclose(video.timestamps_s, target.timestamps_s, rtol=0, atol=1e-5)):
        raise ValueError("Rectification changed frame size or timing")
    pinhole = Camera(Intrinsics(camera.intrinsics.K), camera.R, camera.t)
    source = dict(report["source"], rectified_from_sha256=report["video_sha256"], rectification=transform)
    result = Calibration(CourtMapping.from_camera(pinhole), source, pinhole).to_report(target)
    (folder / "camera.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    rectify(Path(sys.argv[1]))
