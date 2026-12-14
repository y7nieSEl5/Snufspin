"""Train the optional contact timing model on earlier P and V footage only."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from contact_timing import PAD, SEEDS, TimingEnsemble, TimingNet
from frame_score import peaks
from score import index, read_rows
from stroke_net import save, sequences

EARLY = ("p2", "p3", "v4", "v5")


def dense_reports(root, keys):
    return index(
        r
        for p in sorted((root / "attributes/dense").glob("*.jsonl"))
        if p.name not in {"t1-pose.jsonl", "t2-pose.jsonl", "t3-pose.jsonl"}
        for r in read_rows(p)
        if r["id"] in keys
    )


def examples(root, keys=EARLY):
    if not set(keys) <= set(EARLY):
        raise ValueError("Unexpected training clip")
    labels = json.loads(Path(__file__).with_name("swing-review.json").read_text())
    with gzip.open(root / "dev-rev50-176.json.gz") as f:
        dev = {r["key"]: r for r in json.load(f)}
    dense = dense_reports(root, keys)
    x, y = [], []
    for k in keys:
        r = dev[k]
        track = dict(r["track"], id=k)
        if track["video_sha256"] != labels[k]["video_sha256"]:
            raise ValueError("Wrong recording")
        marks = labels[k]["swings"]
        times = [t for t, _, _ in marks]
        if not set(times) <= set(r["truth"]):
            raise ValueError("Stroke time differs from reviewed hit")
        # Avoid all other hit windows and unreviewed footage for hard negatives.
        negatives = [
            t
            for t, _ in peaks(r["frame"], 0, 0.2)
            if all(abs(t - u) > 0.5 for u in r["truth"] + r["approx_s"])
            and not any(a - 0.5 < t < b + 0.5 for a, b in r["unknown_s"])
        ]
        for i, player, _, arr in sequences(track, dense[k], times + negatives, PAD):
            x.append(arr)
            y.append(i < len(times) and player == marks[i][1])
    return torch.from_numpy(np.stack(x)), torch.tensor(y, dtype=torch.float32)


def train(data, seed=731):
    torch.manual_seed(seed)
    model = TimingNet()
    x, y = data
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.025)
    curve = torch.exp(-0.5 * (torch.arange(-PAD, PAD + 1) / 1.35) ** 2)
    for _ in range(45):
        for idx in torch.randperm(len(x)).split(64):
            u = x[idx].reshape(len(idx), -1, 9, 3)
            u[:, :, :, :2] += torch.randn_like(u[:, :, :, :2]) * 0.035 * u[:, :, :, 2:]
            u *= torch.rand(*u.shape[:-1], 1) > 0.06
            u[:, :, 8] *= torch.rand(len(idx), 1, 1) > 0.3
            loss = F.binary_cross_entropy_with_logits(
                model(u.flatten(2)), y[idx, None] * curve, pos_weight=torch.tensor(6.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def ensemble(data):
    return TimingEnsemble([train(data, seed) for seed in SEEDS]).eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("review", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    data = examples(args.review)
    print(len(data[0]), data[1].sum())
    save(ensemble(data), args.destination)
