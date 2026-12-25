"""Adapt the passed path encoder on whole linked sequences. No K cutoff."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import read
from features import ACTIVITY, CONTACT_RADIUS, POSE, RATE, WIDTH
from path_net import AnchoredPathNet, court_ownership, local_support

HAND_TOSS_TIMING = "soft35to70_guarded"
LENGTH = 360
CONTEXT = 200  # 60 Hz ticks on each side of a scored interior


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
            self.focus = []
            if "toss_start_s" in d and float(d["toss_start_s"]) >= 0:
                self.focus.append(round(float(d["toss_start_s"]) * RATE))
                begin, end = d["handoff_s"]
                if begin >= 0:
                    self.focus.append(round((begin + end) * RATE / 2))
            if self.y.shape[1] == 3:
                # One tick per labeled contact, independent of target width.
                positive = self.y[:, 2] > 0.5
                self.focus.extend(np.flatnonzero(positive & ~np.r_[False, positive[:-1]]))

        context = Path(path).resolve().parent / "context" / Path(path).name
        self.activity = np.zeros((len(self.y), ACTIVITY), np.float32)
        self.live = np.full(len(self.y), -1, np.float32)
        self.delta = np.full(len(self.y), np.nan, np.float32)
        if not Path(path).stem.startswith("pair-"):
            with np.load(context) as d:
                self.live, self.delta = d["live"], d["offset"]
                if "activity" in d:
                    self.activity = d["activity"]
            assert len(self.y) == len(self.live) == len(self.delta) == len(self.activity)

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
    """Blank one contiguous span in 18% of windows."""
    for i, (clip, left) in enumerate(records):
        if rng.random() < 0.18:
            length = min(len(clip.y) - left, anchor.shape[1])
            size = min(length, rng.integers(60, 241))
            start = rng.integers(length - size + 1)
            anchor[i, start : start + size] = 0


def context_batch(records, length, device):
    activity = np.zeros((len(records), length, ACTIVITY), np.float32)
    live = np.full((len(records), length), -1, np.float32)
    delta = np.full_like(live, np.nan)
    for i, (clip, left) in enumerate(records):
        n = min(length, len(clip.y) - left)
        activity[i, :n] = clip.activity[left : left + n]
        live[i, :n] = clip.live[left : left + n]
        delta[i, :n] = clip.delta[left : left + n]
    return tuple(torch.from_numpy(a).to(device) for a in (activity, live.ravel(), delta.ravel()))


def batch(records, length, device, rng=None):
    # Keep every overlapping tid. Pad only within this batch; blank windows have a null token.
    parts = []
    anchor = np.zeros((len(records), length, WIDTH), np.float32)
    y = np.full((len(records), length, 3), -1, np.float32)
    known = np.zeros((len(records), length), bool)
    for i, (clip, left) in enumerate(records):
        s, o, l = clip.window(left, length)
        if rng is not None:
            keep = rng.random(len(s)) > 0.10
            s, o, l = s[keep], o[keep], l[keep]
        parts.append((clip, s + i * length, o, l))
        n = min(len(clip.y) - left, length)
        anchor[i, :n] = clip.anchor[left : left + n]
        y[i, :n, : clip.y.shape[1]] = clip.y[left : left + n]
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
        torch.from_numpy(y.reshape(-1, 3)).to(device),
        torch.from_numpy(known.flatten()).to(device),
        anchor,
    )


def losses(net, records, rng, hit_weight=12):
    device = next(net.parameters()).device
    x, index, active, y, known, anchor = batch(records, LENGTH, device, rng)
    n = len(y)
    pred, w, null = net.paths(x, index, n, len(records))
    valid = (index >= 0) & x.any(-1)
    positive = null.new_zeros(n).index_add(0, index[valid], w * active[valid])
    exists = torch.zeros_like(known).scatter_(0, index[valid & active], True)
    truth = torch.where(exists, positive, null)
    association = (-truth.clamp_min(1e-7).log() * known).sum() / known.sum().clamp_min(1)
    selected = net.anchor(anchor).reshape(n, 2)
    activity, live, delta = context_batch(records, LENGTH, device)
    ownership = court_ownership(anchor, x, index, w)
    combined, _, live_logit, offset = net.combine(
        selected, pred, local_support(anchor, x, index), null, activity, ownership
    )
    live_loss = F.binary_cross_entropy_with_logits(live_logit, live.clamp_min(0), reduction="none")
    # Simulation supplies many more live ticks than the reviewed downtime intervals.
    classes = torch.stack([live == 0, live == 1])
    counts = classes.sum(1)
    means = (classes * live_loss).sum(1) / counts.clamp_min(1)
    live_loss = means.sum() / (counts > 0).sum().clamp_min(1)
    mask = delta.isfinite()
    offset_loss = F.smooth_l1_loss(offset, delta.nan_to_num(), reduction="none", beta=0.15)
    offset_loss = (offset_loss * mask).sum() / mask.sum().clamp_min(1)
    # Widen the hit target from 35 to 60 ms while preserving unknown labels.
    y = y.clone()
    y[:, 0] = torch.where(y[:, 0] >= 0, y[:, 0].clamp_min(0).pow((35 / 60) ** 2), y[:, 0])
    # Also train the competing decoder directly while the anchor dominates early updates.
    raw = F.binary_cross_entropy_with_logits(
        torch.stack([combined[:, :2], pred[:, :2]]),
        y[:, :2].clamp_min(0).expand(2, -1, -1),
        reduction="none",
        pos_weight=y.new_tensor([hit_weight, 10]),
    ).mean(0)
    visible = y[:, :2] >= 0
    net_mask = y[:, 2] >= 0
    net_loss = F.binary_cross_entropy_with_logits(
        combined[:, 2], y[:, 2].clamp_min(0), pos_weight=y.new_tensor(12.0), reduction="none"
    )
    return (
        (raw * visible).sum() / visible.sum().clamp_min(1)
        + 0.5 * (net_loss * net_mask).sum() / net_mask.sum().clamp_min(1)
        + 0.25 * association
        + 0.25 * live_loss
        + 0.4 * offset_loss
    )


def check_anchors():
    # Same path, time grid, calibration and pose mask as the single-path gate.
    for k in ("p2", "p3", "t1", "t2", "t3"):
        with np.load(f"paths-{k}.npz") as d:
            np.testing.assert_array_equal(d["anchor"], np.load(k + ".npy")[:, :WIDTH])


def train(seed, training_keys=None, hit_weight=12):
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

    auxiliary = [Clip(p) for p in sorted(files[0].resolve().parent.glob("aux-train*.npz"))]
    assert len(auxiliary) == 8

    # Cycle through a shuffled epoch so the fixed 3,200 draws cover all 3,072 hosts.
    order = []

    def draw(pool):
        if pool is syn:
            if not order:
                order.extend(rng.permutation(len(pool)))
            clip = pool[order.pop()]
        else:
            clip = pool[rng.integers(len(pool))]
        last = max(0, len(clip.y) - LENGTH)
        # Random six-second crops often skip the entire opening routine or rare net event.
        if clip.focus and rng.random() < 0.5:
            tick = rng.choice(clip.focus)
            return clip, int(np.clip(tick - rng.integers(60, 210), 0, last))
        return clip, int(rng.integers(last + 1))

    opt = torch.optim.AdamW(net.parameters(), lr=0.00025, weight_decay=0.04, fused=True)
    for step in range(800):
        records = (
            [draw(syn) for _ in range(4)]
            + [draw(real) for _ in range(4)]
            + [draw(stereo), draw(auxiliary)]
        )
        opt.zero_grad(set_to_none=True)
        loss = losses(net, records, rng, hit_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 100 == 0:
            print(step, float(loss.detach()), flush=True)
    torch.save(net.state_dict(), f"multi-{seed}.pt")


@torch.no_grad()
def predict(models, key, trace=None, *, timing="soft35to70"):
    clip = Clip("paths-" + key + ".npz")
    # Score only interiors of overlapping crops to retain temporal context.
    n = len(clip.y)
    classes = ["hit", "bounce"]
    if models[0].net_head is not None:
        classes.append("net")
    out = np.empty((n, len(classes)))
    shifts = np.empty(n)
    live_probability = np.empty(n)
    continuous = torch.from_numpy(clip.anchor).cuda()[None]
    selected = [m.anchor(continuous)[0] for m in models]
    if trace is not None:
        trace["anchor"] = torch.stack(selected).sigmoid().mean(0).cpu().numpy()
        trace["support"] = clip.anchor.any(-1)
        trace["live"] = live_probability
        trace["fragments"] = np.empty_like(out)
        trace["weight"] = np.empty((n, 2))
    for start in range(0, n, 480):
        left = max(0, start - CONTEXT)
        end = min(n, start + 480)
        length = min(n, end + CONTEXT) - left
        x, index, *_ = batch([(clip, left)], length, "cuda")
        support = local_support(continuous[:, left : left + length], x, index)
        values = []
        fragments = []
        weights = []
        offsets = []
        live_scores = []
        activity = torch.from_numpy(clip.activity[left : left + length]).cuda()[None]
        for m, a in zip(models, selected, strict=True):
            a = a[left : left + length]
            f, assoc, null = m.paths(x, index, length)
            ownership = court_ownership(continuous[:, left : left + length], x, index, assoc)
            combined, weight, live, offset = m.combine(a, f, support, null, activity, ownership)
            offsets.append(offset)
            values.append(combined.sigmoid())
            live_scores.append(live.sigmoid())
            if trace is not None:
                fragments.append(f.sigmoid())
                weights.append(weight)

        def interior(rows):
            return torch.stack(rows).mean(0)[start - left : end - left].cpu().numpy()

        out[start:end] = interior(values)
        shifts[start:end] = interior(offsets)
        live_probability[start:end] = interior(live_scores)
        if trace is not None:
            trace["fragments"][start:end] = interior(fragments)
            trace["weight"][start:end] = interior(weights)
    if trace is not None:
        trace["unrefined"] = out.copy()
    raw = out[:, 0].copy()
    applied = contact_offset(shifts * CONTACT_RADIUS, timing)
    out[:, 0] = refine_hits(raw, applied / CONTACT_RADIUS)
    return dict(
        frame_times_s=(np.arange(n) / RATE).tolist(),
        probabilities=out.tolist(),
        classes=classes,
        raw_hit=raw.tolist(),
        live_probability=live_probability.tolist(),
        onset_offset_s=applied.tolist(),
        predicted_offset_s=(shifts * CONTACT_RADIUS).tolist(),
    )


def contact_offset(seconds, timing="soft35to70"):
    """Signed peak displacement in seconds for the evaluated timing policies."""
    if timing in ("soft0to35_guarded", "soft35to70_guarded"):
        # Never move toward the missing side of a real clip boundary. Apply
        # after joining crops so internal seams keep their normal corrections.
        ticks = np.arange(len(seconds))
        outward = ((ticks < CONTEXT) & (seconds < 0)) | (
            (len(seconds) - 1 - ticks < CONTEXT) & (seconds > 0)
        )
        return np.where(outward, 0, contact_offset(seconds, timing.removesuffix("_guarded")))
    if timing == "full":
        return seconds
    if timing == "hard35":
        return np.where(np.abs(seconds) > 0.035, seconds, 0)
    if timing not in ("soft0to35", "soft35to70"):
        raise ValueError(f"Unknown timing policy {timing!r}")
    start = 0 if timing == "soft0to35" else 0.035
    phase = np.clip((np.abs(seconds) - start) / 0.035, 0, 1)
    return seconds * (phase**2 * (3 - 2 * phase))


def refine_hits(scores, shifts):
    # Move local hit maxima before applying the archived 180 ms suppression.
    peaks = np.flatnonzero(
        (scores > np.r_[-np.inf, scores[:-1]]) & (scores >= np.r_[scores[1:], -np.inf])
    )
    ticks = np.rint(peaks + shifts[peaks] * CONTACT_RADIUS * RATE).astype(int)
    out = np.zeros_like(scores)
    np.maximum.at(out, ticks.clip(0, len(scores) - 1), scores[peaks])
    return out


if __name__ == "__main__":
    if not read(Path("parity.json"))["passed"]:
        raise SystemExit("Single-track parity failed")
    check_anchors()
    if sys.argv[1] == "score":
        import gate

        gate.main("multi", predict, AnchoredPathNet)
    else:
        train(int(sys.argv[1]))
