"""Render the calibrated court on the source frames, leaving paint visible between dashes."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .geometry import HALF_SEGMENTS, HIDDEN_LINES, LINES, SEGMENTS, half_turn_camera, project
from .sessions import ALL_SESSIONS, SIDELINE


def overlay(image, camera, sideline=False):
    output = image.copy()
    if sideline and camera["world_to_camera"][2][0] > 0:
        camera = half_turn_camera(camera)
    segments = HALF_SEGMENTS if sideline else SEGMENTS
    for name, (start, end) in zip(LINES, project(camera, segments)):
        if sideline and name in HIDDEN_LINES:
            continue
        length = np.linalg.norm(end - start)
        unit = (end - start) / length
        for distance in np.arange(0, length, 32):
            points = [start + s * unit for s in (distance, min(distance + 19, length))]
            a, b = np.rint(points).astype(int)
            cv2.line(output, a, b, (42, 39, 17), 5, cv2.LINE_AA)
            cv2.line(output, a, b, (218, 255, 0), 2, cv2.LINE_AA)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for day, session in json.loads(args.audit.read_text()).items():
        for side, camera in zip("WE", session["cameras"], strict=True):
            for t in ALL_SESSIONS[day][2]:
                name = f"{day}{side}-{t}.jpg"
                source = cv2.imread(str(args.survey / name))
                if source is None or list(source.shape[1::-1]) != camera["image_size_px"]:
                    raise ValueError(f"missing or wrong-size source frame for {name}")
                if not cv2.imwrite(str(args.output / name), overlay(source, camera, day in SIDELINE),
                                   [cv2.IMWRITE_JPEG_QUALITY, 96]):
                    raise OSError(f"failed to write {name}")


if __name__ == "__main__":
    main()
