from pathlib import Path

import numpy as np
import torch

from .features import ACTIVITY, CONTACT_RADIUS, RATE, WIDTH
from .path_net import court_ownership, local_support

CONTEXT = 200  # 60 Hz ticks on each side of a scored interior


class Clip:
    def __init__(self, path):
        with np.load(path) as d:
            self.x = d["x"]
            self.anchor = d["anchor"]
            self.a = d["active"]
            self.start = d["starts"]
            self.stop = self.start + d["sizes"]
            self.offset = d["sizes"].cumsum() - d["sizes"]
            self.y = d["y"]
            self.known = d["known"]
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


def batch(records, length, device):
    # Keep every overlapping tid. Pad only within this batch; blank windows have a null token.
    parts = []
    anchor = np.zeros((len(records), length, WIDTH), np.float32)
    y = np.full((len(records), length, 3), -1, np.float32)
    known = np.zeros((len(records), length), bool)
    for i, (clip, left) in enumerate(records):
        s, o, l = clip.window(left, length)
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
    anchor = torch.from_numpy(anchor).to(device)
    return (
        inputs,
        torch.from_numpy(idx).to(device),
        torch.from_numpy(active).to(device),
        torch.from_numpy(y.reshape(-1, 3)).to(device),
        torch.from_numpy(known.flatten()).to(device),
        anchor,
    )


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
    if timing == "soft0to35_guarded":
        # Never move toward the missing side of a real clip boundary. Apply
        # after joining crops so internal seams keep their normal corrections.
        ticks = np.arange(len(seconds))
        outward = ((ticks < CONTEXT) & (seconds < 0)) | (
            (len(seconds) - 1 - ticks < CONTEXT) & (seconds > 0)
        )
        return np.where(outward, 0, contact_offset(seconds, "soft0to35"))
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
