"""Run pinned WASB at multiple spatial resolutions on unchanged development clocks."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from wasb_adapt import CHECK, REVIEW, TRAIN, file_sha256, init, inputs, video_row
from wasb_replay_head import batches

DEST = Path("impact")
SHAPES = {512: (512, 288), 768: (768, 448), 1024: (1024, 576)}


def images(video, row, shape):
    if file_sha256(video) != row["video_sha256"]:
        raise ValueError("Wrong source")
    cap = cv2.VideoCapture(str(video))
    try:
        for i in range(len(row["frame_times_s"])):
            ok, frame = cap.read()
            if not ok or list(frame.shape[1::-1]) != row["camera"]["image_size_px"]:
                raise ValueError("Truncated or resized video")
            yield i, cv2.cvtColor(cv2.resize(frame, shape), cv2.COLOR_BGR2RGB)
        if cap.grab():
            raise ValueError("Unexpected trailing frames")
    finally:
        cap.release()


def maxima(logits, size, k=8):
    """Local heatmap maxima and source-pixel coordinates with half-pixel centers."""
    h, w = logits.shape[-2:]
    top = F.max_pool2d(logits, 7, 1, 3)
    score, idx = logits.masked_fill(top != logits, -torch.inf).flatten(2).topk(k, dim=-1)
    x = (idx % w + 0.5) * (size[0] / w) - 0.5
    y = (idx // w + 0.5) * (size[1] / h) - 0.5
    return torch.stack((x, y, score.sigmoid()), dim=-1)


@torch.inference_mode()
def capture(key, width, net, folder=DEST, batch=16, source=None):
    video, row = source or video_row(key)
    if row["id"] != key:
        raise ValueError("Clip identity mismatch")
    size = row["camera"]["image_size_px"]
    path = folder / f"{key}-{width}.npz"
    if path.exists():
        read(path, row)
        return
    shape = SHAPES[width]
    frames = []
    for start, windows in batches(images(video, row, shape), batch):
        if start != len(frames):
            raise ValueError("Clock mismatch")
        x = inputs(torch.as_tensor(np.array(windows), device="cuda"))
        with torch.autocast("cuda", dtype=torch.float16):
            logits = net(x)[0]
        if tuple(logits.shape) != (len(windows), 3, shape[1], shape[0]):
            raise ValueError("Wrong detector scale")
        frames.extend(maxima(logits.float(), size).cpu().numpy())
    data = np.stack(frames)
    if len(data) + 2 != len(row["frame_times_s"]) or not np.isfinite(data).all():
        raise ValueError("Wrong heatmaps")
    with path.open("xb") as out:
        np.savez_compressed(out, peaks=data, video_sha256=row["video_sha256"])
    print(key, width, len(data), int((data[..., 2] >= 0.5).sum()), flush=True)


def read(path, row):
    with np.load(path, allow_pickle=False) as data:
        if str(data["video_sha256"]) != row["video_sha256"] or len(data["peaks"]) + 2 != len(
            row["frame_times_s"]
        ):
            raise ValueError("Wrong cache")
        return data["peaks"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys", nargs="+", choices=TRAIN + CHECK + REVIEW)
    p.add_argument("--width", type=int, choices=tuple(SHAPES), default=1024)
    a = p.parse_args()
    DEST.mkdir(exist_ok=True)
    model, *_ = init()
    for key in a.keys:
        capture(key, a.width, model)
