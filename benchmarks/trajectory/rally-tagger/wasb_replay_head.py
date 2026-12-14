"""Paired batched detector replay on unmodified source clocks."""

import argparse
import copy
import json
from collections import deque

import numpy as np
import torch

from wasb_adapt import (
    CHECK,
    OUT,
    REVIEW,
    WEIGHTS_SHA256,
    affine,
    frames,
    init,
    inputs,
    video_row,
)


def adapted(net, path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["base"] != WEIGHTS_SHA256:
        raise ValueError("Checkpoint mismatch")
    result = copy.deepcopy(net)
    expected = {k for k in result.state_dict() if k.startswith(("stage4.", "final_layers."))}
    if saved["delta"].keys() != expected:
        raise ValueError("Unexpected adapted blocks")
    result.load_state_dict(saved["delta"], strict=False)
    return result.eval()


def batches(images, size):
    tail = deque(maxlen=3)
    batch = []
    for i, image in images:
        tail.append(image)
        if len(tail) == 3:
            batch.append(tuple(tail))
        if len(batch) == size:
            yield i - len(batch) - 1, batch
            batch = []
    if batch:
        yield i - len(batch) - 1, batch


def selection(blobs, tracker, size):
    prior = {}
    for i, candidates in enumerate(blobs):
        p = tracker.update(
            [{"xy": np.array([x, y]), "score": s, "scale": 0} for x, y, s in candidates]
        )
        if p["visi"] and 0 <= p["x"] < size[0] and 0 <= p["y"] < size[1]:
            prior[i] = [float(p["x"]), float(p["y"])]
    return prior


@torch.inference_mode()
def replay(key, models, transform, post, tracker, folder):
    _, row = video_row(key)
    size = row["camera"]["image_size_px"]
    inv = torch.from_numpy(affine(row, transform, 1))
    blobs = {arm: [[] for _ in row["frame_times_s"]] for arm in models}
    n = 0
    for start, windows in batches(frames(key, transform), 16):
        if n != start:
            raise ValueError("Skipped window")
        n += len(windows)
        x = inputs(torch.as_tensor(np.array(windows), device="cuda"))
        for arm, net in models.items():
            hm = post.run(net(x), {0: inv.expand(len(windows), -1, -1)})
            for i in range(len(windows)):
                for j in range(3):
                    candidates = hm[i][j][0]
                    blobs[arm][i + j + start].extend(
                        [
                            [float(a), float(b), float(s)]
                            for (a, b), s in zip(
                                candidates["xys"], candidates["scores"], strict=True
                            )
                        ]
                    )
    if n + 2 != len(row["frame_times_s"]):
        raise ValueError("Wrong frame count")
    if not hasattr(np, "Inf"):
        np.Inf = np.inf
    results = {}
    for arm, raw in blobs.items():
        chosen = selection(raw, tracker(), size)
        results[arm] = {"video_sha256": row["video_sha256"], "blobs": raw, "selected": chosen}
        print(key, arm, n + 2, len(chosen), sum(map(len, raw)), flush=True)
    with (folder / f"{key}.json").open("x") as stream:
        json.dump(results, stream, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keys", nargs="+", choices=CHECK + REVIEW)
    parser.add_argument("--steps", type=int, default=240)
    args = parser.parse_args()
    folder = OUT / f"replay-{args.steps}"
    folder.mkdir(exist_ok=True)
    base, transform, post, tracker = init()
    models = {"pinned": base, "tuned": adapted(base, OUT / f"head-{args.steps}.pt")}
    for key in args.keys:
        replay(key, models, transform, post, tracker, folder)
