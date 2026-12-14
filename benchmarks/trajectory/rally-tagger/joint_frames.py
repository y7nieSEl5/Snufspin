"""Experimental offline ball-only tagger on a shared 60 Hz clock."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from activity_data import observations, training_masks
from activity_model import EVENTS, HZ, LIVE, STATES, segments, targets
from score import read_rows
from wasb_replay import mass, replay

RATE = 60
POOL = RATE // HZ
PHASES = ("dead", "incoming_to_near", "incoming_to_far", "rebound_to_near", "rebound_to_far")
REAL = Path("../abcd/reviewed-final/train.jsonl")
INPUTS = 16


def with_mass(row, cache, lens=None, source=None):
    if not cache.exists():
        return row
    data = json.loads(cache.read_text())
    blobs = data["blobs"]
    if source is not None:
        # Some training reviews cover only a prefix of the original clip.
        track = json.loads(source.read_text())
        n = len(row["frame_times_s"])
        if (
            track["video_sha256"] != row["video_sha256"]
            or len(track["timestamps_s"]) != len(blobs)
            or track["timestamps_s"][:n] != row["frame_times_s"]
        ):
            raise ValueError("Training prefix mismatch")
        blobs = blobs[:n]
    if row["video_sha256"] != data["video_sha256"] or len(blobs) != len(row["frame_times_s"]):
        raise ValueError("WASB source mismatch")
    if lens is not None:
        blobs, _ = lens.candidates(blobs, {})
    times = dict(zip(row["frame_times_s"], blobs, strict=True))
    samples = [dict(s, mass=mass(times[s["time_s"]], s["pixel"])) for s in row["samples"]]
    scores = [s["mass"] for s in samples if s["mass"] > 0]
    if scores:
        print(
            row["id"],
            "mass available",
            len(scores),
            len(samples),
            "p10/50/90",
            np.quantile(scores, [0.1, 0.5, 0.9]),
        )
    return dict(row, samples=samples)


def encode(row):
    clock = row["frame_times_s"]
    duration = round(2 * clock[-1] - clock[-2], 10)
    n = int(np.ceil(round(duration * HZ, 8))) * POOL
    x = np.zeros((n, INPUTS), np.float32)
    t = np.array([s["time_s"] for s in row["samples"]])
    if not len(t):
        return x, duration
    if t[0] < 0 or t[-1] >= duration or np.any(np.diff(t) <= 0):
        raise ValueError("Invalid observation clock")
    cam = row["camera"]
    uv = (np.array([s["pixel"] for s in row["samples"]]) - cam["principal_px"]) / cam["focal_px"]
    r = np.column_stack((uv, np.ones(len(t)))) @ cam["world_to_camera"]
    r /= np.linalg.norm(r, axis=1)[:, None]
    dt = np.diff(t)
    v = np.diff(r, axis=0) / dt[:, None]
    v[dt > 0.18] = 0
    v = np.arcsinh(8 * v)
    m = np.array([s.get("mass", 0) for s in row["samples"]])
    grid = np.arange(n) / RATE
    i = np.searchsorted((t[1:] + t[:-1]) / 2, grid)
    d = (grid - t[i]) * RATE
    x[:] = np.column_stack(
        (
            np.abs(d) < 0.51,
            d / 6,
            r[i],
            uv[i],
            np.minimum(1, np.r_[1, dt][i] * 6),
            np.minimum(1, np.r_[dt, 1][i] * 6),
            np.vstack((np.zeros(3), v))[i],
            np.vstack((v, np.zeros(3)))[i],
            np.log1p(m[i]) / 3,
        )
    )
    x[abs(d) > 6] = 0
    if not np.isfinite(x).all():
        raise ValueError("Invalid features")
    return x, duration


def example(row, truth, real=False):
    x, _ = encode(row)
    n = len(x)
    grid = np.arange(n) / RATE
    y, _ = targets(truth, n // POOL, real)
    z = np.zeros((n, 3), np.float32)
    mask = np.ones_like(z, dtype=bool)
    if real:
        mask[:] = False
        for k, name in enumerate(EVENTS):
            for a, b in truth["coverage_s"][name]:
                mask[:, k] |= (a <= grid) & (grid <= b)
    for event in truth["events"]:
        k = EVENTS.index(event["kind"])
        d = abs(grid - event["time_s"])
        if "uncertain_s" in event:
            mask[d <= event["uncertain_s"], k] = False
        else:
            z[:, k] = np.maximum(z[:, k], np.exp(-0.5 * (d / 0.025) ** 2))
    z[~mask] = -1
    # One categorical target for distractor or one of the five clean phases.
    phase = np.full(n, -1)
    if not real:
        by_frame = {round(s["time_s"] * truth["fps"]): s for s in truth["samples"]}
        for sample in row["samples"]:
            t = sample["time_s"]
            s = by_frame.get(round(t * truth["fps"]))
            if s is not None and round(t * RATE) < n:
                phase[round(t * RATE)] = 1 + PHASES.index(s["phase"]) if s["clean"] else 0
    return torch.from_numpy(np.column_stack((x, z, phase, y.repeat(POOL))).astype(np.float32))


def prepare(source, dest, profile):
    masks = training_masks(REAL)
    blocks = json.loads(profile.read_text()) if profile else None
    rng = np.random.default_rng(701)
    extra = np.random.default_rng(703)
    rows = []
    for truth in read_rows(source):
        obs = observations(truth, masks, rng)
        if blocks:
            obs = replay(obs, blocks, extra)
        rows.append(example(obs, truth))
    torch.save(rows, dest)
    print(dest, len(rows), sum(map(len, rows)) / RATE / 3600, flush=True)


def conv(channels, d):
    return nn.Sequential(
        nn.Conv1d(channels, channels, 3, padding=d, dilation=d),
        nn.SiLU(),
        nn.Dropout(0.08),
        nn.Conv1d(channels, channels, 1),
    )


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Conv1d(INPUTS, 64, 1)
        self.fast = nn.ModuleList(conv(64, d) for d in (1, 2, 4, 8, 16))
        self.slow = nn.ModuleList(conv(64, d) for d in (1, 2, 4, 8, 16))
        self.states = nn.Conv1d(64, len(STATES), 1)
        self.phase = nn.Conv1d(64, len(PHASES) + 1, 1)
        self.events = nn.Sequential(nn.Conv1d(128, 64, 1), nn.SiLU(), nn.Conv1d(64, 3, 1))

    def forward(self, x):
        h = self.input(x.transpose(1, 2))
        for block in self.fast:
            h = h + block(h)
        c = F.avg_pool1d(h, POOL)
        for block in self.slow:
            c = c + block(c)
        z = self.events(torch.cat([h, c.repeat_interleave(POOL, dim=2)], dim=1))
        return z.transpose(1, 2), self.states(c).transpose(1, 2), self.phase(h)


def load_joint(path):
    net = Joint()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


@torch.no_grad()
def predict(models, row):
    x, end = encode(row)
    results = [model(torch.from_numpy(x)[None]) for model in models]
    scores = torch.stack([z[0].sigmoid() for z, _, _ in results]).mean(0).numpy()
    state = torch.stack([y[0].softmax(-1) for _, y, _ in results]).mean(0).numpy()
    times = np.arange(len(scores)) / RATE
    valid = times < end
    frame = {"frame_times_s": times[valid].tolist(), "probabilities": scores[valid].tolist()}
    pred = {
        "id": row["id"],
        "video_sha256": row["video_sha256"],
        "duration_s": end,
        "observations": len(row["samples"]),
        "states": segments(state.argmax(1), end),
        "live": state[:, LIVE:].sum(1).tolist(),
    }
    return frame, pred


def loss(model, batch, joint):
    x = batch[:, :, :INPUTS].clone()
    x[:, :, -1] *= torch.rand((len(batch), 1), device=x.device) > 0.5
    z, y, phase = model(x)
    truth = batch[:, :, INPUTS : INPUTS + 3]
    event = F.binary_cross_entropy_with_logits(
        z, truth.clamp_min(0), reduction="none", pos_weight=z.new_tensor([14.0, 14.0, 30.0])
    )
    valid = truth >= 0
    cost = (event * valid).sum() / valid.sum().clamp_min(1)
    if not joint:
        return cost
    lp = y.log_softmax(-1)
    coarse = torch.stack([lp[..., :LIVE].logsumexp(-1), lp[..., LIVE:].logsumexp(-1)], -1)
    logits = torch.cat([lp, coarse], -1)
    labels = batch[:, ::POOL, -1].long()
    cls = F.nll_loss(logits.transpose(1, 2), labels, ignore_index=-1, reduction="sum") / (
        labels >= 0
    ).sum().clamp_min(1)
    q = batch[:, :, -2].long()
    obs = F.cross_entropy(phase, q, ignore_index=-1, reduction="sum") / (q >= 0).sum().clamp_min(1)
    return cost + 0.35 * cls + 0.08 * obs


def sampler(rows, device):
    # Draw whole clock-aligned crops, with no wraparound or cross-session context.
    width = 12 * RATE
    sizes = [len(r) // POOL for r in rows]
    starts = torch.tensor(np.cumsum([0] + sizes[:-1]), device=device)
    lengths = torch.tensor(sizes, device=device)
    data = torch.cat(rows).to(device)
    offsets = torch.arange(width, device=device)

    def sample(n):
        i = torch.randint(len(rows), (n,), device=device)
        shift = (
            torch.rand(n, device=device) * (lengths[i] - width // POOL + 1).clamp_min(1)
        ).long()
        idx = (starts[i] + shift)[:, None] * POOL + offsets
        out = data[idx.clamp_max(len(data) - 1)]
        padded = (offsets >= lengths[i, None] * POOL)[:, :, None]
        out[:, :, :INPUTS].masked_fill_(padded, 0.0)
        out[:, :, INPUTS:].masked_fill_(padded, -1.0)
        return out

    return sample


def train(source, dest, seed, joint, steps):
    torch.manual_seed(seed)
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    synth = sampler(torch.load(source, map_location="cpu", weights_only=True), device)
    real = sampler(
        [
            example(
                with_mass(
                    r,
                    Path("../weak") / f"{r['id']}.json",
                    source=Path("../abcd") / r["id"] / "track.json",
                ),
                r,
                True,
            )
            for r in read_rows(REAL)
        ],
        device,
    )
    net = Joint().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    for step in range(steps + 100):
        if step == steps:
            for g in opt.param_groups:
                g["lr"] = 0.00025
        batch = synth(48) if step < steps else torch.cat([synth(36), real(12)])
        opt.zero_grad(set_to_none=True)
        cost = loss(net, batch, joint)
        cost.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if (step + 1) % 400 == 0 or step + 1 == steps + 100:
            print(dest, step + 1, cost.item(), flush=True)
    torch.save(net.cpu().state_dict(), dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "train"))
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--profile", type=Path)
    p.add_argument("--seed", type=int, default=801)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--events-only", action="store_true")
    a = p.parse_args()
    if a.dest.exists():
        p.error("Expected new output")
    if a.action == "prepare":
        prepare(a.source, a.dest, a.profile)
    else:
        train(a.source, a.dest, a.seed, not a.events_only, a.steps)
