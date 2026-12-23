"""Exploratory temporal readout. Same features, group splits and source masks."""

import sys
from pathlib import Path

import numpy as np
import torch
from evaluate import ARMS, GROUPS, TRAIN, exposures, read, valid
from torch import nn


class Temporal(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.person = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 32))
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(32, 32, 5, dilation=d, padding=2 * d),
                    nn.BatchNorm1d(32),
                    nn.SiLU(),
                    nn.Dropout(0.15),
                )
                for d in (1, 2, 4, 8, 16)
            ]
        )
        self.out = nn.Conv1d(32, 1, 1)

    def forward(self, x, index, length):
        # Max over people and exposures in each 1/30 s bin. No clip identifier.
        z = self.person(x).relu() * (x.abs().sum(-1, keepdim=True) > 0)
        idx = index[None, :, None].expand_as(z)
        a = z.new_zeros((len(ARMS), length, z.size(-1))).scatter_reduce(
            1, idx, z, "amax"
        )
        a = a.transpose(1, 2)
        for layer in self.blocks:
            a = a + layer(a)
        return self.out(a).squeeze(1)


def sample(table, train, test, refs):
    data, slices = {}, []
    scale = torch.from_numpy(
        np.concatenate([table[k][2] for k in sorted(train)], axis=1)
    )
    scale = scale.square().mean((0, 1)).sqrt().clamp_min(0.01)
    for k in sorted(train | test):
        ts, frames, x = table[k]
        bins = np.rint((ts - ts[0]) * 30).astype(int)
        clock = ts[0] + np.arange(bins[-1] + 1) / 30
        index = torch.from_numpy(bins[frames])
        x = (torch.from_numpy(x) / scale).clamp(-12, 12)
        data[k] = ts, clock, x, index
        if k in train:
            dt = abs(clock[:, None] - refs[k]["truth"]).min(1)
            y = torch.tensor(np.exp(-0.5 * (dt / 0.052) ** 2), dtype=torch.float32)
            mask = torch.tensor([valid(t, refs[k]) for t in clock])
            for i in range(0, len(y), 768):
                j = min(i + 768, len(y))
                left, right = max(0, i - 62), min(len(y), j + 62)
                s = slice(*torch.searchsorted(index, torch.tensor([left, right])))
                slices.append(
                    (
                        x[:, s],
                        index[s] - left,
                        right - left,
                        slice(i - left, j - left),
                        y[i:j],
                        mask[i:j],
                    )
                )
    return data, slices


def train_one(table, train, test, refs, seed):
    torch.manual_seed(seed)
    data, slices = sample(table, train, test, refs)
    model = Temporal(slices[0][0].size(-1))
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(8.0))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(14):
        for j in torch.randperm(len(slices)):
            x, index, length, crop, target, mask = slices[j]
            if not mask.any():
                continue
            p = model(x, index, length)[:, crop][:, mask]
            opt.zero_grad()
            loss(p, target[mask].expand_as(p)).backward()
            opt.step()
    model.eval()
    scores = {}
    with torch.no_grad():
        for k in sorted(test):
            ts, clock, x, index = data[k]
            values = model(x, index, len(clock)).sigmoid().numpy()
            scores[k] = np.stack([np.interp(ts, clock, a) for a in values])
    return scores


if __name__ == "__main__":
    torch.set_num_threads(1)
    refs = read(Path("data/meta.json"))["refs"]
    table = {k: exposures(k) for k in refs}
    seed = int(sys.argv[1])
    scores = {}
    for test in (*GROUPS, table.keys() - TRAIN):
        scores.update(train_one(table, TRAIN - test, test, refs, seed))
    np.savez(f"scores-{seed}.npz", **scores)
