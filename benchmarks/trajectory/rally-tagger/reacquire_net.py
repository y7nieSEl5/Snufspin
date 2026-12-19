"""Temporal contact scoring for independently associated paths."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from court_contacts import baseline
from phase_model import features, grid, observations


def encode(track, frame, motion):
    times = grid(track)
    core = features(track, frame, motion)
    center, scale = baseline(track)
    clock = np.array(track["frame_times_s"])
    xy = observations(track)
    good = np.isfinite(xy).all(1)
    pos = np.zeros((len(times), 2))
    if good.any():
        ts = clock[good]
        j = ts.searchsorted(times)
        a, b = np.maximum(j - 1, 0), j.clip(max=len(ts) - 1)
        idx = np.where(abs(ts[a] - times) < abs(ts[b] - times), a, b)
        mask = abs(ts[idx] - times) <= 0.017
        pos[mask] = (xy[good][idx[mask]] - center) / [scale, -scale]
    steps = []
    for lag in (2, 5):
        vel = np.zeros_like(pos)
        delta = (pos[lag:] - pos[:-lag]) / lag
        valid = core[lag:, 3] * core[:-lag, 3]
        vel[lag:] = delta * valid[:, None]
        steps.extend([abs(vel[:, 0]), vel[:, 1], np.linalg.norm(vel, axis=1)])
    return np.clip(np.column_stack([
        core[:, :8], abs(pos[:, 0]) / 6, pos[:, 1] / 3, *steps,
        motion.reshape(len(times), -1)
    ]), -2, 2).astype(np.float32)


class ContactNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        layers = []
        for dilation in (1, 2, 4, 8):
            layers.extend([
                nn.Conv1d(width, 32, 5, dilation=dilation, padding=2*dilation),
                nn.GELU(), nn.Dropout1d(0.1)
            ])
            width = 32
        self.body = nn.Sequential(*layers, nn.Conv1d(width, 1, 1))

    def forward(self, x):
        return self.body(x.transpose(1, 2))[:, 0]


def fit(examples, seed, steps=500):
    """Sample context windows uniformly in time. Mask unreviewed intervals."""
    torch.manual_seed(seed)
    windows = []
    for x, target, valid in examples:
        windows.append(torch.tensor(np.c_[x, target, valid], dtype=torch.float32)
                       .unfold(0, 192, 32).transpose(1, 2))
    data = torch.cat(windows)
    net = ContactNet(data.size(2) - 2)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        batch = data[torch.randint(len(data), (16,))]
        logit = net(batch[:, :, :-2])
        target = batch[:, :, -2]
        loss = F.binary_cross_entropy_with_logits(
            logit, target, reduction="none", pos_weight=target.new_tensor(5.)
        )
        mask = batch[:, 30:-30, -1]
        value = (loss[:, 30:-30] * mask).sum() / mask.sum().clamp(min=1)
        opt.zero_grad()
        value.backward()
        opt.step()
        sched.step()
    return net.eval()


def additions(clock, base, probability, threshold=0.65):
    """Limit changes to supported new calls away from all previous calls."""
    out = list(base)
    for j in np.argsort(-probability, kind="stable"):
        if probability[j] < threshold:
            break
        if probability[j] < probability[max(0, j - 7):j + 8].max():
            continue
        t = float(clock[np.argmin(abs(clock - j / 30))])
        if all(abs(t - s) >= 0.45 for s in out):
            out.append(t)
    return sorted(out)


def train_ensemble(records, dest, seeds=(731, 732, 733)):
    """records contains pairs of feature arrays and verified hit references."""
    from sequence_eval import valid

    samples = []
    for x, ref in records:
        ts = np.arange(len(x)) / 30
        delta = np.min(abs(ts[:, None] - ref["truth"]), axis=1)
        target = np.exp(-0.5 * (delta / 0.06) ** 2)
        samples.append((x, target, np.array([valid(ref, u) for u in ts])))
    states = [fit(samples, seed).state_dict() for seed in seeds]
    np.savez_compressed(dest, **{k: np.stack([s[k].numpy() for s in states]) for k in states[0]})


@torch.inference_mode()
def predict(x, checkpoint):
    net = ContactNet(x.shape[1]).eval()
    scores = []
    with np.load(checkpoint, allow_pickle=False) as params:
        for state in zip(*params.values(), strict=True):
            net.load_state_dict({k: torch.from_numpy(a) for k, a in zip(params, state)})
            scores.append(net(torch.from_numpy(x)[None])[0].sigmoid().numpy())
    return np.mean(scores, axis=0)


def main():
    """Refit one ensemble from an ordered manifest of training clips."""
    import argparse
    import json
    from pathlib import Path

    from court_contacts import models
    from phase_model import continuous

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--motion", action="store_true")
    args = parser.parse_args()
    timing = models()[0]
    records = []
    seen = set()
    for item in json.loads(args.manifest.read_text()):
        def read(name):
            return json.loads((args.manifest.parent / item[name]).read_text())

        tr, alt = read("track"), read("alternate")
        if any(tr[k] != alt[k] for k in ("id", "video_sha256", "camera", "frame_times_s")):
            raise ValueError("Different alternate source")
        if tr["video_sha256"] in seen:
            raise ValueError("Repeated training video")
        seen.add(tr["video_sha256"])
        pose = read("players") if args.motion else None
        if pose is not None and any(tr[k] != pose[k] for k in ("id", "video_sha256")):
            raise ValueError("Different pose source")
        width = 24 if args.motion else 16
        parts = [
            encode(t, read(name), continuous(t, pose, timing))[:, :width]
            for t, name in [(tr, "frames"), (alt, "signal")]
        ]
        records.append((np.hstack(parts), read("ref")))
    with args.output.open("xb") as stream:
        train_ensemble(records, stream)


if __name__ == "__main__":
    main()
