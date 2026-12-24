"""Apply the frozen ensemble to label-free clips and seal paired calls."""

import argparse
import json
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


def main(root, paired):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    keys = list(read(root / "plan.json"))
    for key in keys:
        DIR[key[0]] = (root / "raw").resolve()
    frozen = Path("frozen-model")
    policy = read(frozen / "policy.json")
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
        assert row["video_sha256"] == pose["video_sha256"]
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
        frames = predict(models, k, timing=policy["timing"])
        peaks = scorer.peaks(frames, 0, 0.0)
        sealed[k] = {
            "video_sha256": row["video_sha256"],
            "hybrid": [t for t, p in peaks if p >= policy["threshold"]],
        }
        if "net" in frames["classes"]:
            sealed[k]["net"] = scorer.peaks(frames, 2, 0.5)
        if paired:
            prior = read(root / "replay" / f"{k}-live.json")
            assert prior["video_sha256"] == row["video_sha256"]
            sealed[k]["live_play"] = prior["hits_s"]
    (root / "sealed").mkdir(exist_ok=True)
    with (root / "sealed" / "predictions.json").open("x") as f:
        json.dump(sealed, f, allow_nan=False, sort_keys=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--hybrid-only", action="store_true")
    args = parser.parse_args()
    main(args.root, not args.hybrid_only)
