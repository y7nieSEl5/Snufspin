import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch

from .activity_context import activity, save
from .compete import predict
from .data import read
from .dense import detect
from .features import RATE, WIDTH
from .frame_score import peaks as peak_list
from .path_net import AnchoredPathNet
from .prepare_gate import bodies, real
from .tiles import load
from .tracks import detectors, pack, store


def infer(root, backbone, upstream, keys):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    keys = keys or list(read(root / "plan.json"))
    if not keys or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", k) for k in keys):
        raise ValueError("Invalid clip IDs")
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate clip IDs")
    (root / "hits").mkdir(exist_ok=True)
    for key in keys:
        output = root / "hits" / f"{key}.json"
        if output.exists():
            raise FileExistsError(output)

    frozen = backbone
    policy = read(frozen / "policy.json")
    timing = "soft0to35_guarded"
    models = []
    for seed in policy["seeds"]:
        weights = torch.load(frozen / f"multi-{seed}.pt", weights_only=True)
        model = AnchoredPathNet.from_checkpoint(weights).cuda().eval()
        models.append(model)
    tiles = None

    for k in keys:
        folder = root / "raw" / k
        row = read(folder / "contact.jsonl")
        pose = read(folder / f"{k}-30.jsonl")
        if row["video_sha256"] != pose["video_sha256"]:
            raise ValueError(f"{k} pose and track belong to different videos")
        if not Path(k + ".tile").exists():
            if tiles is None:
                tiles = load(upstream).half().to(memory_format=torch.channels_last)
            detect(tiles, k, row, folder)
        t = np.array(row["frame_times_s"])
        anchor = real(row, {"truth": [], "unknown_s": [], "approx_s": []}, pose)[:, :WIDTH].astype(
            "f"
        )
        grid = np.arange(len(anchor)) / RATE
        _, chunks = pack(row["camera"], t, detectors(k, row, folder), bodies(pose, row, t), grid)
        name = "paths-" + k
        store(
            name,
            grid,
            chunks,
            np.full((len(grid), 2), -1, "f"),
            np.zeros(len(grid), bool),
            anchor,
        )
        save(
            name,
            np.full(len(grid), -1, "f"),
            np.full(len(grid), np.nan, "f"),
            activity(pose, grid),
        )
        frames = predict(models, k, timing=timing)
        peaks = peak_list(frames, 0, 0.0)
        hits = [t for t, p in peaks if p >= policy["threshold"]]
        nets = peak_list(frames, 2, 0.5) if "net" in frames["classes"] else None
        # The feature grid extends through the inferred last exposure.
        # Export only times bracketed by actual source frames.
        last = row["frame_times_s"][-1]
        result = {
            "video_sha256": row["video_sha256"],
            "hits_s": [min(u, last) for u in hits],
            "net": [(min(u, last), p) for u, p in nets],
            "hit_peaks": [(min(u, last), float(p)) for u, p in peaks],
            "hit_live": [
                (min(u, last), frames["live_probability"][round(u * RATE)]) for u, _ in peaks
            ],
            "detector": "hand_toss",
            "threshold": policy["threshold"],
            "timing": timing,
        }
        path = root / "hits" / f"{k}.json"
        with path.open("x") as f:
            json.dump(result, f, allow_nan=False, sort_keys=True)


if __name__ == "__main__":
    import sys

    infer(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
