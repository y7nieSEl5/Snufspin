"""Adapt the passed path encoder on whole linked sequences. No K cutoff."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import read
from features import POSE, WIDTH
from path_net import PathNet

LENGTH = 360


class Clip:
    def __init__(self, path):
        with np.load(path) as d:
            self.x = d["x"]
            self.a = d["active"]
            self.start = d["starts"]
            self.stop = self.start + d["sizes"]
            self.offset = d["sizes"].cumsum() - d["sizes"]
            self.y = d["y"]
            self.known = d["known"]

    def window(self, left, length):
        right = left + length
        ix = np.flatnonzero((self.start < right) & (self.stop > left))
        start = self.start[ix].clip(min=left)
        offsets = self.offset[ix] + start - self.start[ix]
        sizes = np.minimum(self.stop[ix], right) - start
        return start - left, offsets, sizes


def batch(records, length, device, rng=None):
    # Keep every overlapping tid. Pad only within this batch; blank windows have a null token.
    parts = []
    y = np.full((len(records), length, 2), -1, np.float32)
    known = np.zeros((len(records), length), bool)
    for i, (clip, left) in enumerate(records):
        s, o, l = clip.window(left, length)
        if rng is not None:
            keep = rng.random(len(s)) > 0.10
            s, o, l = s[keep], o[keep], l[keep]
        parts.append((clip, s + i * length, o, l))
        n = min(len(clip.y) - left, length)
        y[i, :n] = clip.y[left : left + n]
        known[i, :n] = clip.known[left : left + n]
    count = max(1, sum(len(s) for _, s, _, _ in parts))
    size = max(1, max(l.max(initial=0) for _, _, _, l in parts))
    x = np.zeros((count, size, WIDTH), np.float32)
    active = np.zeros((count, size), bool)
    idx = np.full((count, size), -1, np.int64)
    first = 0
    for clip, s, o, l in parts:
        # Vectorize only occupied entries to avoid expanding the feature matrix per tick.
        ii = np.repeat(np.arange(len(l)), l)
        jj = np.arange(len(ii)) - np.repeat(l.cumsum() - l, l)
        x[first + ii, jj] = clip.x[o[ii] + jj]
        idx[first + ii, jj] = s[ii] + jj
        active[first + ii, jj] = clip.a[o[ii] + jj]
        first += len(l)
    inputs = torch.from_numpy(x).to(device)
    if rng is not None:
        if rng.random() < 0.45:
            inputs[:, :, POSE] = 0
        if rng.random() < 0.5:
            inputs[:, :, [3, 6, 9, 13, 17, 21, 25, 29, 33]] *= -1
    return (
        inputs,
        torch.from_numpy(idx).to(device),
        torch.from_numpy(active).to(device),
        torch.from_numpy(y.reshape(-1, 2)).to(device),
        torch.from_numpy(known.flatten()).to(device),
    )


def losses(net, records, rng):
    x, index, active, y, known = batch(records, LENGTH, "cuda", rng)
    n = len(y)
    pred, w, null = net.paths(x, index, n, len(records))
    valid = (index >= 0) & x.any(-1)
    positive = null.new_zeros(n).index_add(0, index[valid], w * active[valid])
    exists = torch.zeros_like(known).scatter_(0, index[valid & active], True)
    truth = torch.where(exists, positive, null)
    association = (-truth.clamp_min(1e-7).log() * known).sum() / known.sum().clamp_min(1)
    raw = F.binary_cross_entropy_with_logits(
        pred, y.clamp_min(0), pos_weight=y.new_tensor([12, 10]), reduction="none"
    )
    return (raw * (y >= 0)).sum() / (y >= 0).sum().clamp_min(1) + 0.25 * association


def train(seed):
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(seed)
    net = PathNet().cuda()
    net.load_state_dict(torch.load(f"gate-{seed}.pt", weights_only=True))
    files = sorted(Path().glob("paths-??.npz"))
    assert len(files) == 29
    real = [Clip(p) for p in files if p.stem[6] not in "pt"]
    syn = [Clip(p) for p in sorted(Path().glob("hy-*.npz"))]
    stereo = [Clip(p) for p in sorted(Path().glob("pair-*.npz"))]
    assert len(real) == 24 and len(stereo) == 244 and len(syn) >= 500

    def draw(pool):
        clip = pool[rng.integers(len(pool))]
        return clip, int(rng.integers(max(1, len(clip.y) - LENGTH + 1)))

    opt = torch.optim.AdamW(net.parameters(), lr=0.00025, weight_decay=0.04, fused=True)
    for step in range(800):
        records = [draw(syn) for _ in range(4)] + [draw(real) for _ in range(4)] + [draw(stereo)]
        opt.zero_grad(set_to_none=True)
        loss = losses(net, records, rng)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 100 == 0:
            print(step, float(loss.detach()), flush=True)
    torch.save(net.state_dict(), f"multi-{seed}.pt")


@torch.no_grad()
def predict(models, key):
    clip = Clip("paths-" + key + ".npz")
    # Score only interiors of overlapping crops to retain temporal context.
    n = len(clip.y)
    out = np.empty((n, 2))
    for start in range(0, n, 480):
        left = max(0, start - 200)
        end = min(n, start + 480)
        length = min(n, end + 200) - left
        x, index, *_ = batch([(clip, left)], length, "cuda")
        values = torch.stack([m.paths(x, index, length)[0].sigmoid() for m in models]).mean(0)
        out[start:end] = values[start - left : end - left].cpu().numpy()
    return dict(frame_times_s=(np.arange(n) / 60).tolist(), probabilities=out.tolist())


if __name__ == "__main__":
    if not read(Path("parity.json"))["passed"]:
        raise SystemExit("Single-track parity failed")
    if sys.argv[1] == "score":
        import gate

        gate.main("multi", predict)
    else:
        train(int(sys.argv[1]))
