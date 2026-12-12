"""Recover a fixed pinhole camera from a verified broadcast court homography."""

import argparse
import json
from pathlib import Path

import numpy as np

from snufspin.calibration import Intrinsics
from snufspin.court_fit import fit_court
from snufspin.video import read_sample_frames, probe_video


def centered_focal(homography, width, height):
    """Use both orthogonality and equal metric column norms."""
    cx, cy = (width - 1) / 2, (height - 1) / 2
    directions = np.array(homography)[:, :2].copy()
    directions[:2] -= np.outer([cx, cy], directions[2])
    directions[:2] /= width
    directions /= np.linalg.norm(directions)
    a, b = directions.T
    coefficient = np.array([2 * (a[:2] @ b[:2]), a[:2] @ a[:2] - b[:2] @ b[:2]])
    constant = np.array([2 * a[2] * b[2], a[2] ** 2 - b[2] ** 2])
    strength = coefficient @ coefficient
    if strength < 1e-10:
        raise ValueError("Court geometry cannot constrain centered focal length")
    inverse_f_squared = -(coefficient @ constant) / strength
    if not 1 / 5.0 ** 2 <= inverse_f_squared <= 1 / 0.25 ** 2:
        raise ValueError("Estimated focal length is outside the calibration envelope")
    f = width / np.sqrt(inverse_f_squared)
    return Intrinsics([[f, 0, cx], [0, f, cy], [0, 0, 1]])


def recover(video_path, plane_path):
    plane = json.loads(plane_path.read_text())
    video = probe_video(video_path)
    points = {int(i): row for i, row in plane["diagnostics"]["landmarks"].items()}
    intrinsics = centered_focal(plane["court_mapping"]["H"], video.width, video.height)
    images = dict(read_sample_frames(video, sorted(points)))
    source = dict(plane["source"], intrinsics_method="centered_metric_court_axes")
    camera, diagnostics = fit_court(images, points, source, intrinsics)
    if camera is None or camera.camera is None:
        raise ValueError(f"Fixed camera fit rejected: {diagnostics.get('pose_status', diagnostics['status'])}")
    return dict(camera.to_report(video), diagnostics=diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("plane_fit", type=Path)
    args = parser.parse_args()
    print(json.dumps(recover(args.video, args.plane_fit), indent=2, allow_nan=False))
