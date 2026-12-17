"""Temporal phase model with synthetic bounce impostors and optional pose channels."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from phase_model import PhaseNet, features, grid
from phase_replay import GROUPS, dataset
from stroke_net import save
from train_contact_timing import EARLY


def targets(r):
    times = grid(r["track"])

    def gaussian(events):
        if not events:
            return np.zeros(len(times))
        delta = times[:, None] - np.array(events)
        return np.exp(-0.5 * (delta / 0.055) ** 2).max(1)

    # This is a temporal proxy for preparation, not an annotated player state.
    pre = np.zeros(len(times))
    for t in r["truth"]:
        pre[(times > t - 0.75) & (times < t - 0.13)] = 1
    mask = np.ones(len(times))
    for a, b in r["unknown_s"]:
        mask[(times >= a) & (times < b)] = 0
    for t in r["approx_s"]:
        mask[abs(times - t) <= 0.1] = 0
    return np.c_[gaussian(r["truth"]), gaussian(r["bounces"]), pre, mask]


def fit(rows, keys, seed=731, impostors=True):
    if not keys or not set(keys) <= set(EARLY):
        raise ValueError("Unexpected training set")
    torch.manual_seed(seed)
    net = PhaseNet()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.02)
    data = []
    for k in keys:
        r = rows[k]
        a = np.c_[r["features"], targets(r)]
        # Overlapping examples cover the entire clock, including inactive periods.
        data.extend(a[j : j + 128] for j in range(0, len(a) - 127, 48))
    data = torch.tensor(np.stack(data), dtype=torch.float32)
    pos = torch.tensor([8.0, 7.0, 1.5])
    for epoch in range(18):
        for ix in torch.randperm(len(data)).split(48):
            batch = data[ix]
            x, y, valid = batch[:, :, :12], batch[:, :, 12:15], batch[:, :, 15]
            # Inject a false hit response near some bounces. True contacts remain intact.
            false_peak = y[:, :, 1] * torch.rand(len(ix), 1) * 0.9
            if impostors:
                x[:, :, 0] = torch.maximum(x[:, :, 0], false_peak)
            x[:, :, :3] *= 0.8 + 0.4 * torch.rand(len(ix), 1, 3)
            x[:, :, 8:] *= torch.rand(len(ix), 1, 1) > 0.25
            x[:, :, 3:8] *= torch.rand(len(ix), 128, 1) > 0.07
            z = net(x)
            loss = F.binary_cross_entropy_with_logits(z, y, reduction="none", pos_weight=pos)
            loss = (loss * valid[:, :, None]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def attach(rows, dest):
    for k, r in rows.items():
        with np.load(dest / f"{k}-scan.npz") as cache:
            if str(cache["video_sha256"]) != r["track"]["video_sha256"] or not np.array_equal(
                cache["times"], r["track"]["frame_times_s"]
            ):
                raise ValueError("Stale timing scan")
            r.update(motion=cache["motion"], calls=cache["calls"])
        r["features"] = features(r["track"], r["frame"], r["motion"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    root, dest = map(Path, sys.argv[1:])
    _, rows = dataset(root)
    attach(rows, dest)
    for group, keys in GROUPS.items():
        net = fit(rows, [k for k in EARLY if k not in keys])
        save(net, dest / f"{group}-phase.npz")
        print(group, flush=True)
