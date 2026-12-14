"""Expand February supervision using both endpoints of each synchronized pair."""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from gap_views import rays
from impact_peaks import DEST
from stereo_audit import consensus, pair_views, pixels, positions
from stereo_check import intersect
from wasb_adapt import AUDIT, TRAIN, affine, file_sha256, init, load, video_row

DATA = DEST / "train"


def one_sided(points, times):
    """Keep a measured endpoint of a clean short arc. Training only, no extrapolation."""
    ts, xyz, err = points
    good = err < 0.10
    ts, xyz = ts[good], xyz[good]
    result = {}
    for sign in (-1, 1):
        for j, t in enumerate(ts):
            a, b = ts.searchsorted([t - 0.16, t + 0.16])
            ids = slice(a, j + 1) if sign < 0 else slice(j, b)
            dt = ts[ids] - t
            if len(dt) < 7 or np.ptp(dt) < 0.105:
                continue
            p = xyz[ids]
            matrix = np.column_stack((np.ones(len(dt)), dt, dt**2))
            coef = np.linalg.lstsq(matrix, p, rcond=None)[0]
            center, v, acc = coef
            rms = np.sqrt(np.mean(np.sum((matrix @ coef - p) ** 2, axis=1)))
            if (
                rms > 0.055
                or abs(v[0]) < 6
                or abs(v[0]) > 55
                or np.linalg.norm(acc) > 40
                or math.dist(xyz[j], center) > 0.07
                or not 0.08 < center[2] < 5
                or abs(center[1] - 5.485) > 6
            ):
                continue
            i = int(np.searchsorted(times, t))
            if i < len(times) and abs(times[i] - t) < 1e-6:
                result[i] = center
    return result


def examples(key):
    if key not in TRAIN:
        raise ValueError("February only")
    views = pair_views(key)
    info = load(AUDIT / "full" / f"{key}.json")
    if [r["id"] for r, _ in views] != info["views_in_order"]:
        raise ValueError("Unexpected sources")
    rays_by_view = [rays(r) for r, _ in views]
    for j, (row, cache) in enumerate(views):
        times = np.array(row["frame_times_s"])
        arcs = []
        endpoints = []
        for k in range(len(views)):
            if k == j:
                continue
            pair = info["pairs"][f"{min(j, k)}-{max(j, k)}"]
            if not pair["accepted"]:
                continue
            lag = pair["lag"] if j < k else -pair["lag"]
            pts = intersect(rays_by_view[j], rays_by_view[k], lag)
            first = times if j < k else times + lag
            for dest, values in (
                (arcs, positions(pts, times, True)),
                (endpoints, one_sided(pts, times)),
            ):
                dest.append(
                    pixels(
                        row,
                        {i: p for i, p in values.items() if int(first[i] // 30) in pair["active"]},
                    )
                )
        label = consensus(arcs + endpoints)
        if not label:
            continue
        name = row["id"]
        if j == 0:
            path, _ = video_row(key)
        else:
            path = (Path("stereo") if name == "train2-28" else AUDIT / name) / "clip.mp4"
        difficult = {
            i
            for i, q in label.items()
            if not any(math.dist(p[:2], q) <= 12 for p in cache["blobs"][i])
        }
        extra = set(label) - set(consensus(arcs))
        print(name, len(label), len(extra), len(difficult), flush=True)
        yield path, row, label, difficult, extra


def save(path, row, labels, difficult, extra, transform):
    if file_sha256(path) != row["video_sha256"]:
        raise ValueError("Wrong training video")
    n = len(row["frame_times_s"])
    starts = sorted({i - j for i in labels for j in range(3) if 0 <= i - j < n - 2})
    order = sorted({i + j for i in starts for j in range(3)})
    matrix = affine(row, transform)
    images = np.empty((len(order), 288, 512, 3), np.uint8)
    cap = cv2.VideoCapture(str(path))
    try:
        cursor = 0
        for j, i in enumerate(order):
            while cursor < i:
                if not cap.grab():
                    raise ValueError("Truncated video")
                cursor += 1
            ok, frame = cap.read()
            cursor += 1
            if not ok or list(frame.shape[1::-1]) != row["camera"]["image_size_px"]:
                raise ValueError("Wrong image size")
            images[j] = cv2.cvtColor(cv2.warpAffine(frame, matrix, (512, 288)), cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    xy = np.full((n, 2), -100, dtype=np.float32)
    for i, q in labels.items():
        xy[i] = matrix @ [*q, 1]
    idx = np.array(starts)[:, None] + np.arange(3)
    weight = 1 + 2 * np.isin(idx, list(difficult)).any(1) + np.isin(idx, list(extra)).any(1)
    torch.save(
        {
            "images": torch.from_numpy(images),
            "xy": torch.from_numpy(xy[idx]),
            "idx": torch.from_numpy(np.searchsorted(order, idx)),
            "weight": torch.tensor(weight, dtype=torch.float32),
            "video_sha256": row["video_sha256"],
        },
        DATA / (row["id"] + ".pt"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=TRAIN)
    a = p.parse_args()
    DATA.mkdir(exist_ok=True, parents=True)
    _, transform, *_ = init()
    for args in examples(a.key):
        save(*args, transform)
