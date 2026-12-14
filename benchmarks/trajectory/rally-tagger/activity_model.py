"""Offline activity sequence model. Only measured tracks and frozen scores enter inference."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from retention import complement
from score import read_rows
from video_integrity import protect

HZ = 10
STATES = ("idle", "carry", "pass", "dribble", "loose", "serve", "rally", "delayed_return")
LIVE = STATES.index("serve")
EVENTS = ("hit", "bounce", "net")


def features(row, frame):
    times = np.asarray(row["frame_times_s"])
    if (
        row["id"] != frame["id"]
        or tuple(frame["classes"]) != EVENTS
        or len(times) < 2
        or times[0] != 0
        or np.any(np.diff(times) <= 0)
        or len(times) != len(frame["frame_times_s"])
        or not np.allclose(times, frame["frame_times_s"], atol=0.0001, rtol=0)
    ):
        raise ValueError("Mismatched source, clock or event classes")
    duration = round(float(2 * times[-1] - times[-2]), 10)
    n = int(np.ceil(round(duration * HZ, 8)))
    t = np.array([s["time_s"] for s in row["samples"]])
    if len(t) and (t[0] < 0 or t[-1] >= duration or np.any(np.diff(t) <= 0)):
        raise ValueError("Invalid ball clock")
    # Keep peaks, including contacts on frames without measured observations.
    scores = np.zeros((n, 3))
    prob = np.asarray(frame["probabilities"])
    if (
        prob.shape != (len(times), 3)
        or not np.isfinite(prob).all()
        or np.any((prob < 0) | (prob > 1))
    ):
        raise ValueError("Invalid frame probabilities")
    np.maximum.at(scores, (times * HZ).astype(int), prob)
    motion = np.zeros((n, 9))
    if len(t):
        camera = row["camera"]
        uv = (np.array([s["pixel"] for s in row["samples"]]) - camera["principal_px"]) / camera[
            "focal_px"
        ]
        rays = np.column_stack((uv, np.ones(len(t)))) @ camera["world_to_camera"]
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        dt = np.diff(t, prepend=-1)
        velocity = np.diff(rays, axis=0, prepend=rays[:1]) / dt[:, None]
        velocity[dt > 0.18] = 0
        speed = np.linalg.norm(velocity, axis=1)
        prev = np.vstack((np.zeros(3), velocity[:-1]))
        alignment = (velocity * prev).sum(1) / (speed * np.linalg.norm(prev, axis=1) + 1e-6)
        values = np.column_stack(
            (
                np.ones(len(t)),
                dt <= 0.18,
                rays[:, 2],
                np.log1p(10 * speed),
                np.tanh(velocity * 4),
                alignment,
                speed > 3,
            )
        )
        idx = (t * HZ).astype(int)
        np.add.at(motion, idx, values)
        motion[:, 1:] /= np.maximum(1, motion[:, :1])
        motion[:, 0] /= np.maximum(1, np.bincount((times * HZ).astype(int), minlength=n))
    x = np.column_stack((motion, scores)).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite features")
    return x, duration


def targets(row, n, real=False):
    t = (np.arange(n) + 0.5) / HZ
    # -1 means unreviewed. Real intervals provide partial labels, never a
    # fabricated identity for the particular activity within live or dead time.
    if real:
        if row["recording"] not in {"02_27_2026", "03_06_2026"}:
            raise ValueError("Nontraining date")
        y = np.full(n, -1)
        for a, b in row["coverage_s"]["hit"]:
            y[(a <= t) & (t <= b)] = len(STATES) + 1
        for a, b in row["downtime_s"]:
            y[(a <= t) & (t < b) & (y >= 0)] = len(STATES)
    else:
        starts, names = zip(*row["states"])
        if starts[0] != 0 or min(np.diff(starts), default=1) <= 0:
            raise ValueError("Noncontiguous activity sequence")
        y = np.array([STATES.index(k) for k in names])[np.searchsorted(starts, t, side="right") - 1]
    z = np.zeros((n, 3), np.float32)
    for event in row["events"]:
        k = EVENTS.index(event["kind"])
        dist = abs(t - event["time_s"])
        if "uncertain_s" in event:
            z[dist <= event["uncertain_s"], k] = -1
        else:
            z[:, k] = np.where(
                z[:, k] < 0, -1, np.maximum(z[:, k], np.exp(-0.5 * (dist / 0.065) ** 2))
            )
    return y, z


class Activity(nn.Module):
    """Noncausal convolutions over +/- 3.1 s. No player fields."""

    def __init__(self):
        super().__init__()
        self.input = nn.Conv1d(12, 48, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(48, 48, 3, dilation=d, padding=d),
                nn.SiLU(),
                nn.Dropout(0.1),
                nn.Conv1d(48, 48, 1),
            )
            for d in (1, 2, 4, 8, 16)
        )
        self.output = nn.Conv1d(48, len(STATES) + 3, 1)

    def forward(self, x, mask):
        h = self.input(x.transpose(1, 2)) * mask[:, None]
        for block in self.blocks:
            h = (h + block(h)) * mask[:, None]
        return self.output(h).transpose(1, 2)


def losses(output, y, z):
    # Marginalize over all compatible states for coarse interval labels.
    state = output[..., : len(STATES)].log_softmax(-1)
    pooled = torch.stack([state[..., :LIVE].logsumexp(-1), state[..., LIVE:].logsumexp(-1)], -1)
    logp = torch.cat((state, pooled), dim=-1)
    activity = F.nll_loss(logp.transpose(1, 2), y, ignore_index=-1)
    logits = output[..., len(STATES) :]
    valid = (y[..., None] >= 0) & (z >= 0)
    event = F.binary_cross_entropy_with_logits(
        logits, z.clamp_min(0), reduction="none", pos_weight=z.new_tensor([12.0, 12.0, 30.0])
    )
    return activity, (event * valid).sum() / valid.sum().clamp_min(1)


def segments(ids, duration):
    edges = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)]
    return [
        [float(a / HZ), min(float(b / HZ), duration), STATES[ids[a]]]
        for a, b in itertools.pairwise(edges)
    ]


def predict(model, row, frame, *, include_scores=False):
    x, end = features(row, frame)
    with torch.no_grad():
        inputs = torch.as_tensor(x, device=next(model.parameters()).device)[None]
        logits = model(inputs, torch.ones_like(inputs[:, :, 0]))[0]
        scores = logits[:, : len(STATES)].softmax(-1).cpu().numpy()
    return {
        "id": row["id"],
        "video_sha256": row.get("video_sha256"),
        "duration_s": end,
        "observations": len(row["samples"]),
        **({"state_scores": scores} if include_scores else {}),
        "states": segments(scores.argmax(1), end),
        "live": scores[:, LIVE:].sum(1).tolist(),
    }


def propose(pred, calls, stalls, threshold=0.05, margin=2.0):
    """Only offer sustained quiet interiors. Missing evidence alone never requests a cut."""
    end = pred["duration_s"]
    if pred["id"] != calls["id"]:
        raise ValueError("Wrong event source")
    if len(pred["live"]) != int(np.ceil(round(end * HZ, 8))):
        raise ValueError("Incomplete activity clock")
    hits = [e["time_s"] for e in calls["hits"]]
    keep = [[0, min(end, margin)], [max(0, end - margin), end]]
    if pred["observations"] < 8:
        keep.append([0, end])
    for t in hits:
        keep.append([max(0, t - 2.5), min(end, t + 2.5)])
    for i, p in enumerate(pred["live"]):
        if not 0 <= p <= 1:
            raise ValueError("Invalid activity probability")
        if p >= threshold:
            keep.append([max(0, i / HZ - margin), min(end, (i + 1) / HZ + margin)])
    cuts = [[a, b] for a, b in complement(keep, end) if b - a >= 2.5]
    return protect(dict(pred, hits_s=hits, remove_s=cuts), stalls)


def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["states"] != STATES or ckpt["hz"] != HZ:
        raise ValueError("Incompatible activity checkpoint")
    model = Activity()
    model.load_state_dict(ckpt["model"])
    return model.eval()


def run(checkpoint, tracks, frames, events, guarded, dest):
    model = load_checkpoint(checkpoint)
    sources = map(read_rows, (tracks, frames, events, guarded))
    with dest.open("x") as out:
        for row, frame, calls, guard in zip(*sources, strict=True):
            if (
                guard["id"] != row["id"]
                or guard["video_sha256"] != row["video_sha256"]
                or "stalled_s" not in guard
            ):
                raise ValueError("Unverified video integrity")
            pred = predict(model, row, frame)
            result = propose(pred, calls, guard["stalled_s"])
            print(json.dumps(result, allow_nan=False), file=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "tracks", "frames", "events", "guarded", "dest"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
