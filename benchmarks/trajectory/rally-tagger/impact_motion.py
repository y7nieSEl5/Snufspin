"""Extract transient bright points directly from native video, without labels or pose."""

import argparse
from collections import deque

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from impact_peaks import DEST
from wasb_adapt import CHECK, REVIEW, TRAIN, file_sha256, video_row

GAP = 4


def contrast(bgr):
    b, g, r = bgr.float().unbind(-1)
    # Preserve white as well as yellow balls against colored courts.
    return (g + 0.15 * r - 0.35 * b).unsqueeze(1)


def bright(signal, count=24):
    """Short-lived local responses, with a broader surround to suppress large motions."""
    prev, here, after = signal[: -2 * GAP], signal[GAP:-GAP], signal[2 * GAP :]
    change = (here - torch.maximum(prev, after)).relu()
    local = F.avg_pool2d(change, 3, 1, 1)
    coarse = F.avg_pool2d(change, 4, 4)
    surround = F.interpolate(F.avg_pool2d(coarse, 5, 1, 2), size=change.shape[-2:], mode="nearest")
    score = (local - 1.65 * surround) * (0.5 + 0.5 * (here / 130).clamp(0, 1))
    pool, idx = F.max_pool2d(score, 4, 4, return_indices=True)
    pool = pool.masked_fill(pool < F.max_pool2d(pool, 5, 1, 2), -torch.inf)
    value, j = pool.flatten(1).topk(count, dim=1)
    i = idx.flatten(1).gather(1, j)
    w = change.shape[-1]
    return torch.stack((i % w, i // w, value.clamp_min(0)), dim=-1)


@torch.inference_mode()
def capture(key, source=None, device="cuda", batch=16, dest=None):
    path, row = source or video_row(key)
    if row["id"] != key or file_sha256(path) != row["video_sha256"]:
        raise ValueError("Wrong input")
    dest = dest or DEST / f"{key}-motion.npz"
    if dest.exists():
        read(row, dest)
        return
    if min(len(row["frame_times_s"]), batch) <= 2 * GAP:
        raise ValueError("Not enough frames for temporal contrast")
    cap = cv2.VideoCapture(str(path))
    queue = deque()
    tail = None
    result = []
    times = row["frame_times_s"]
    try:
        for i in range(len(times)):
            ok, frame = cap.read()
            if not ok or list(frame.shape[1::-1]) != row["camera"]["image_size_px"]:
                raise ValueError("Frame mismatch")
            queue.append(frame)
            if len(queue) == batch or i + 1 == len(times):
                new = contrast(torch.as_tensor(np.stack(queue), device=device))
                signal = new if tail is None else torch.cat((tail, new))
                result.extend(bright(signal).cpu().numpy())
                tail = signal[-2 * GAP :].clone()
                queue.clear()
        if cap.grab():
            raise ValueError("Long source")
    finally:
        cap.release()
    data = np.pad(np.stack(result), ((GAP, GAP), (0, 0), (0, 0)))
    if len(data) != len(times):
        raise ValueError("Exposure mismatch")
    with dest.open("xb") as out:
        np.savez_compressed(out, peaks=data, video_sha256=row["video_sha256"])
    print(key, len(data), np.percentile(data[:, 0, 2], [10, 50, 90]), flush=True)


def read(row, dest=None):
    with np.load(dest or DEST / (row["id"] + "-motion.npz"), allow_pickle=False) as data:
        if str(data["video_sha256"]) != row["video_sha256"] or len(data["peaks"]) != len(
            row["frame_times_s"]
        ):
            raise ValueError("Wrong motion cache")
        return data["peaks"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys", nargs="+", choices=TRAIN + CHECK + REVIEW)
    args = p.parse_args()
    cv2.setNumThreads(1)
    DEST.mkdir(exist_ok=True)
    for key in args.keys:
        capture(key)
