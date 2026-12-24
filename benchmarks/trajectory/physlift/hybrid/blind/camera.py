"""Fit recording-specific pinholes from static court paint before the paired replay."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

# Left to right in the 960 x 544 temporally median background image.
# The near service line is held out of the fit for an independent reprojection check.
MARKS = {
    "g1": [
        [(93, 449), (198, 447), (805, 438), (908, 437)],
        [(380, 238), (405, 238), (553, 237), (578, 237)],
        [(313, 331), (490, 329), (664, 327)],
    ],
    "g2": [
        [(145, 442), (246, 440), (832, 436), (932, 437)],
        [(395, 194), (419, 194), (569, 193), (594, 193)],
        [(340, 305), (514, 303), (691, 303)],
    ],
}


def fit(key):
    near, far, holdout = map(np.asarray, MARKS[key])
    xyz = np.array([(x, y, 0) for x in [0, 23.77] for y in [10.97, 9.60, 1.37, 0]])
    pixels = np.concatenate([near, far])
    orientation = np.array([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])

    def matrices(v):
        rot = cv2.Rodrigues(v[:3])[0] @ orientation
        K = np.array([[v[6], 0, 479.5], [0, v[6] * 544 / 540, 271.5], [0, 0, 1.0]])
        return rot, K

    def project(v, points):
        rot, K = matrices(v)
        q = (points - v[3:6]) @ rot.T @ K.T
        return q[:, :2] / q[:, 2:]

    def residual(v):
        return (project(v, xyz) - pixels).ravel()

    v = least_squares(
        residual,
        [0.16, 0, 0, -8, 5.485, 3, 650],
        bounds=(
            [-0.8, -0.6, -0.5, -25, -5, 0.5, 200],
            [0.9, 0.6, 0.5, -2, 16, 10, 2000],
        ),
        loss="soft_l1",
    ).x
    rot, K = matrices(v)
    errors = np.linalg.norm(
        project(v, np.array([(5.485, y, 0) for y in [9.60, 5.485, 1.37]])) - holdout,
        axis=1,
    )
    cal = {
        "image_shape": {"width": 960, "height": 544},
        "camera_model": "pinhole",
        "dist_coeffs": [],
        "K": K.tolist(),
        "R_w2c": rot.tolist(),
        "t_c2w": v[3:6].tolist(),
    }
    return cal, {
        "baseline_rms_px": float(np.sqrt(np.mean(residual(v) ** 2))),
        "held_service_errors_px": errors.tolist(),
    }


if __name__ == "__main__":
    output = Path(sys.argv[1])
    output.mkdir(exist_ok=True)
    for k in MARKS:
        cal, metrics = fit(k)
        (output / (k + ".json")).write_text(json.dumps(cal))
        print(k, json.dumps(metrics), flush=True)
