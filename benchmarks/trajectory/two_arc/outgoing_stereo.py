"""Triangulate withheld post-bounce CalTennis centers on three synchronized clips."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.trajectory.run_pilot import read_json, write_json
from benchmarks.trajectory.run_stereo import average_speed, secondary_pixel, triangulate
from snufspin.calibration import Camera, Intrinsics


def camera(cal):
    return Camera(Intrinsics(cal["K"], cal["distortion"]), cal["R"], cal["t"])


def compare(cameras, shot, offset):
    second = [(frame, x, y) for frame, _, x, y in shot["secondary"]]
    stamps = {row[0]: row[1] for row in shot["secondary"]}
    points, rejected = {}, Counter()
    for frame, time, x, y in shot["primary"]:
        pixel, linked = secondary_pixel(time + offset, second, stamps)
        if pixel is None:
            rejected["no_adjacent_secondary_marks"] += 1
            continue
        xyz, details = triangulate(cameras, ([x, y], pixel))
        if xyz is not None:
            points[frame] = dict(time_s=time, secondary_frames=linked, xyz_m=xyz.tolist(), **details)
        else:
            rejected[details["reason"]] += 1
    return points, rejected


def summarize_points(points):
    if len(points) < 2:
        return {"pairs": len(points)}
    samples = list(points.values())
    t = np.array([p["time_s"] for p in samples])
    xyz = np.array([p["xyz_m"] for p in samples])
    return dict(pairs=len(points), span_ms=float(1000*(t[-1]-t[0])), speed_kmh=average_speed(xyz, t),
                largest_pixel_residual=max(max(p["reprojection_px"]) for p in samples))


def score(marks):
    cameras = camera(marks["primary_camera"]), camera(marks["secondary_camera"])
    offset = marks["secondary_minus_primary_s"]
    report = {}
    for shot in marks["shots"]:
        variants = {}
        for ms in (-8.3, 0., 8.3):
            variants[ms], rejected = compare(cameras, shot, offset + ms/1000.)
            if ms == 0.:
                nominal_rejections = rejected
        common = set.intersection(*(set(v) for v in variants.values()))
        report[shot["id"]] = dict(primary_marks=len(shot["primary"]), secondary_marks=len(shot["secondary"]),
                                  nominal=summarize_points(variants[0.]), nominal_points=variants[0.],
                                  nominal_rejections=nominal_rejections,
                                  common_frames=sorted(common),
                                  sync_sensitivity={ms: summarize_points({f: points[f] for f in sorted(common)})
                                                    for ms, points in variants.items()})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("marks", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, score(read_json(args.marks)))
