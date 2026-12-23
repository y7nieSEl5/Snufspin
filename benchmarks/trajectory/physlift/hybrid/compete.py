"""Adapt the passed path encoder on whole linked sequences. No K cutoff."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import read
from features import POSE, WIDTH
from path_net import AnchoredPathNet, local_support

LENGTH = 360


class Clip:
    def __init__(self, path):
        with np.load(path) as d:
            self.x = d["x"]
            self.anchor = d["anchor"]
            self.simulated_sources = Path(path).stem.startswith(("hy-", "pair-"))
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


def augment_sources(inputs, simulated):
    # Draw once per track, including distractors, so source cannot encode identity.
    # The fourth outcome masks source (zero, also the full-frame encoding).
    codes = inputs.new_tensor([0.0, 1 / 3, 2 / 3, 0.0])
    choice = torch.randint(len(codes), (len(inputs), 1), device=inputs.device)
    valid = simulated[:, None] & inputs.any(-1)
    inputs[..., 40] = torch.where(valid, codes[choice], inputs[..., 40])


def augment_anchors(anchor, records, rng):
    """Apply one mutually exclusive corruption per sampled training window."""
    clean = anchor.copy()
    lengths = [min(len(c.y) - left, anchor.shape[1]) for c, left in records]
    observed = [np.flatnonzero(row[:, 0]) for row in clean]
    for i, length in enumerate(lengths):
        draw = rng.random()
        if draw >= 0.50:
            continue
        size = min(length, int(rng.integers(60, 241)))
        if draw < 0.35:
            if rng.random() < 0.25:
                size = length
            start = rng.integers(length - size + 1)
            anchor[i, start : start + size] = 0
        else:
            donors = [
                j
                for j, (clip, _) in enumerate(records)
                if clip is not records[i][0] and observed[j].size
            ]
            if not donors:
                continue
            j = rng.choice(donors)
            size = min(size, lengths[j])
            src = np.clip(rng.choice(observed[j]) - size // 2, 0, lengths[j] - size)
            start = rng.integers(length - size + 1)
            anchor[i, start : start + size] = clean[j, src : src + size]


def batch(records, length, device, rng=None):
    # Keep every overlapping tid. Pad only within this batch; blank windows have a null token.
    parts = []
    anchor = np.zeros((len(records), length, WIDTH), np.float32)
    y = np.full((len(records), length, 2), -1, np.float32)
    known = np.zeros((len(records), length), bool)
    for i, (clip, left) in enumerate(records):
        s, o, l = clip.window(left, length)
        if rng is not None:
            keep = rng.random(len(s)) > 0.10
            s, o, l = s[keep], o[keep], l[keep]
        parts.append((clip, s + i * length, o, l))
        n = min(len(clip.y) - left, length)
        anchor[i, :n] = clip.anchor[left : left + n]
        y[i, :n] = clip.y[left : left + n]
        known[i, :n] = clip.known[left : left + n]
    count = max(1, sum(len(s) for _, s, _, _ in parts))
    size = max(1, max(l.max(initial=0) for _, _, _, l in parts))
    x = np.zeros((count, size, WIDTH), np.float32)
    active = np.zeros((count, size), bool)
    idx = np.full((count, size), -1, np.int64)
    simulated = np.zeros(count, bool)
    first = 0
    for clip, s, o, l in parts:
        # Vectorize only occupied entries to avoid expanding the feature matrix per tick.
        ii = np.repeat(np.arange(len(l)), l)
        jj = np.arange(len(ii)) - np.repeat(l.cumsum() - l, l)
        x[first + ii, jj] = clip.x[o[ii] + jj]
        idx[first + ii, jj] = s[ii] + jj
        active[first + ii, jj] = clip.a[o[ii] + jj]
        simulated[first : first + len(l)] = clip.simulated_sources
        first += len(l)
    if rng is not None:
        augment_anchors(anchor, records, rng)
    inputs = torch.from_numpy(x).to(device)
    anchor = torch.from_numpy(anchor).to(device)
    if rng is not None:
        augment_sources(inputs, torch.from_numpy(simulated).to(device))
        if rng.random() < 0.45:
            inputs[:, :, POSE] = 0
            anchor[:, :, POSE] = 0
        if rng.random() < 0.5:
            for stream in (inputs, anchor):
                stream[:, :, [3, 6, 9, 13, 17, 21, 25, 29, 33]] *= -1
    return (
        inputs,
        torch.from_numpy(idx).to(device),
        torch.from_numpy(active).to(device),
        torch.from_numpy(y.reshape(-1, 2)).to(device),
        torch.from_numpy(known.flatten()).to(device),
        anchor,
    )


def losses(net, records, rng):
    x, index, active, y, known, anchor = batch(records, LENGTH, "cuda", rng)
    n = len(y)
    pred, w, null = net.paths(x, index, n, len(records))
    valid = (index >= 0) & x.any(-1)
    positive = null.new_zeros(n).index_add(0, index[valid], w * active[valid])
    exists = torch.zeros_like(known).scatter_(0, index[valid & active], True)
    truth = torch.where(exists, positive, null)
    association = (-truth.clamp_min(1e-7).log() * known).sum() / known.sum().clamp_min(1)
    selected = net.anchor(anchor).reshape(n, 2)
    combined, _ = net.combine(selected, pred, local_support(anchor, x, index), null)
    # Also train the competing decoder directly while the anchor dominates early updates.
    raw = F.binary_cross_entropy_with_logits(
        torch.stack([combined, pred]),
        y.clamp_min(0).expand(2, -1, -1),
        reduction="none",
        pos_weight=y.new_tensor([12, 10]),
    ).mean(0)
    return (raw * (y >= 0)).sum() / (y >= 0).sum().clamp_min(1) + 0.25 * association


def check_anchors():
    # Same path, time grid, calibration and pose mask as the single-path gate.
    for k in ("p2", "p3", "t1", "t2", "t3"):
        with np.load(f"paths-{k}.npz") as d:
            np.testing.assert_array_equal(d["anchor"], np.load(k + ".npy")[:, :WIDTH])


def train(seed, training_keys=None):
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(seed)
    net = AnchoredPathNet().cuda()
    net.initialize(torch.load(f"gate-{seed}.pt", weights_only=True))
    files = sorted(Path().glob("paths-??.npz"))
    assert len(files) == 29
    if training_keys is None:
        training_keys = {p.stem[6:] for p in files if p.stem[6] not in "pt"}
        assert len(training_keys) == 24
    real = [Clip(p) for p in files if p.stem[6:] in training_keys]
    syn = [Clip(p) for p in sorted(Path().glob("hy-*.npz"))]
    stereo = [Clip(p) for p in sorted(Path().glob("pair-*.npz"))]
    assert len(real) == len(training_keys) > 0 and len(stereo) == 244 and len(syn) >= 500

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
def predict(models, key, trace=None):
    clip = Clip("paths-" + key + ".npz")
    # Score only interiors of overlapping crops to retain temporal context.
    n = len(clip.y)
    out = np.empty((n, 2))
    continuous = torch.from_numpy(clip.anchor).cuda()[None]
    selected = [m.anchor(continuous)[0] for m in models]
    if trace is not None:
        trace["anchor"] = torch.stack(selected).sigmoid().mean(0).cpu().numpy()
        trace["support"] = clip.anchor.any(-1)
        trace["fragments"] = np.empty_like(out)
        trace["weight"] = np.empty_like(out)
    for start in range(0, n, 480):
        left = max(0, start - 200)
        end = min(n, start + 480)
        length = min(n, end + 200) - left
        x, index, *_ = batch([(clip, left)], length, "cuda")
        support = local_support(continuous[:, left : left + length], x, index)
        values = []
        fragments = []
        weights = []
        for m, a in zip(models, selected, strict=True):
            a = a[left : left + length]
            f, _, null = m.paths(x, index, length)
            combined, weight = m.combine(a, f, support, null)
            values.append(combined.sigmoid())
            if trace is not None:
                fragments.append(f.sigmoid())
                weights.append(weight)

        def interior(rows):
            return torch.stack(rows).mean(0)[start - left : end - left].cpu().numpy()

        out[start:end] = interior(values)
        if trace is not None:
            trace["fragments"][start:end] = interior(fragments)
            trace["weight"][start:end] = interior(weights)
    return dict(frame_times_s=(np.arange(n) / 60).tolist(), probabilities=out.tolist())


if __name__ == "__main__":
    if not read(Path("parity.json"))["passed"]:
        raise SystemExit("Single-track parity failed")
    check_anchors()
    if sys.argv[1] == "score":
        import gate

        gate.main("multi", predict, AnchoredPathNet)
    else:
        train(int(sys.argv[1]))
