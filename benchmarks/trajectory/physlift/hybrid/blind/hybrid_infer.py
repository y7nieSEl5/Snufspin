"""Export hand_toss hits or reproduce the archived sealed comparison."""

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from activity_context import activity, save
from compete import predict
from dense import DIR, detect
from features import RATE, WIDTH
from holdout_score import archive
from path_net import AnchoredPathNet
from prepare_gate import bodies, real
from tiles import load
from tracks import detectors, pack, store

from data import ROOT, read


def main(root, paired, backbone=None, keys=None):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    keys = keys or list(read(root / "plan.json"))
    if not keys or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", k) for k in keys):
        raise ValueError("Invalid clip IDs")
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate clip IDs")
    if backbone:
        (root / "hits").mkdir(exist_ok=True)
        for key in keys:
            output = root / "hits" / f"{key}.json"
            if output.exists():
                raise FileExistsError(output)
    for key in keys:
        DIR[key[0]] = (root / "raw").resolve()
    frozen = backbone or Path("frozen-model")
    policy = read(frozen / "policy.json")
    timing = "soft0to35_guarded" if backbone else policy["timing"]
    models = []
    for seed in policy["seeds"]:
        weights = torch.load(frozen / f"multi-{seed}.pt", weights_only=True)
        model = AnchoredPathNet.from_checkpoint(weights).cuda().eval()
        models.append(model)
    tiles = None
    scorer = archive()
    sealed = {}
    for k in keys:
        folder = DIR[k[0]] / k
        row = read(folder / "contact.jsonl")
        pose = read(folder / f"{k}-30.jsonl")
        if row["video_sha256"] != pose["video_sha256"]:
            raise ValueError(f"{k} pose and track belong to different videos")
        if not Path(k + ".tile").exists():
            if tiles is None:
                tiles = (
                    load(ROOT / "snufspin-tracker-benchmark/upstream")
                    .half()
                    .to(memory_format=torch.channels_last)
                )
            detect(tiles, k, row)
        t = np.array(row["frame_times_s"])
        anchor = real(row, {"truth": [], "unknown_s": [], "approx_s": []}, pose)[
            :, :WIDTH
        ].astype("f")
        grid = np.arange(len(anchor)) / RATE
        _, chunks = pack(
            row["camera"], t, detectors(k, row), bodies(pose, row, t), grid
        )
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
        peaks = scorer.peaks(frames, 0, 0.0)
        hits = [t for t, p in peaks if p >= policy["threshold"]]
        nets = scorer.peaks(frames, 2, 0.5) if "net" in frames["classes"] else None
        if backbone:
            # The feature grid extends through the inferred last exposure.
            # Export only times bracketed by actual source frames.
            last = row["frame_times_s"][-1]
            result = {
                "video_sha256": row["video_sha256"],
                "hits_s": [min(u, last) for u in hits],
                "net": [(min(u, last), p) for u, p in nets],
                "hit_peaks": [(min(u, last), float(p)) for u, p in peaks],
                "hit_live": [(min(u, last), frames["live_probability"][round(u * RATE)])
                             for u, _ in peaks],
                "detector": "hand_toss",
                "threshold": policy["threshold"],
                "timing": timing,
            }
            path = root / "hits" / f"{k}.json"
            with path.open("x") as f:
                json.dump(result, f, allow_nan=False, sort_keys=True)
            continue
        sealed[k] = {"video_sha256": row["video_sha256"], "hybrid": hits}
        if nets is not None:
            sealed[k]["net"] = nets
        if paired:
            prior = read(root / "replay" / f"{k}-live.json")
            assert prior["video_sha256"] == row["video_sha256"]
            sealed[k]["live_play"] = prior["hits_s"]
    if backbone:
        return
    (root / "sealed").mkdir(exist_ok=True)
    with (root / "sealed" / "predictions.json").open("x") as f:
        json.dump(sealed, f, allow_nan=False, sort_keys=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hybrid-only", action="store_true")
    mode.add_argument("--backbone", type=Path)
    parser.add_argument("--keys", nargs="*")
    args = parser.parse_args()
    main(args.root, not (args.hybrid_only or args.backbone), args.backbone, args.keys)
