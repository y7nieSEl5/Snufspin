"""Learn contact scores from signed flight changes on measured WASB tracks."""

import argparse
from pathlib import Path

import numpy as np
import torch
from court_contacts import baseline, models
from phase_model import continuous, grid, observations
from score import index, read_rows

from joint_paths import read
from reacquire_net import encode, train_ensemble

TRAIN = ("p2", "p3", "t1", "t2", "t3", "v5")
MODES = ("both", "motion", "graph", "physics", "player")


def direction(track):
    """Estimate both flight directions in three windows with independent support.

    Horizontal reflection leaves dot products, vertical displacement and
    relative x direction unchanged. A mask distinguishes missing estimates from stationary observations.
    """
    ts = grid(track)
    clock = np.asarray(track["frame_times_s"])
    center, scale = baseline(track)
    xy = (observations(track) - center) / [scale, -scale]
    good = np.isfinite(xy).all(axis=1)
    t = clock[good]
    xy = xy[good]
    # Sufficient statistics for affine fits, with time shifted back to each query.
    values = np.column_stack((t, t * t, xy, xy * t[:, None]))
    sums = np.vstack((np.zeros(values.shape[1]), values.cumsum(axis=0)))

    def side(lo, hi, sign):
        sums_t, sums_tt, x, y, xt, yt = (sums[hi] - sums[lo]).T
        n = (hi - lo).clip(min=1)
        mean = np.stack((x, y), axis=1) / n[:, None]
        spread = sums_tt - sums_t**2 / n
        coef = np.stack((xt, yt), axis=1) - mean * sums_t[:, None]
        velocity = coef / spread.clip(min=1e-8)[:, None]
        speed = np.linalg.norm(velocity, axis=1)
        ok = (hi - lo >= 2) & (spread > 1e-5) & (speed < 100)
        unit = velocity / speed.clip(min=0.5)[:, None]
        at = mean + (ts - sums_t / n)[:, None] * velocity
        features = np.column_stack(
            (
                ok,
                np.minimum(n / 6, 1),
                abs(unit[:, 0]),
                unit[:, 1],
                np.log1p(speed) / 4,
                abs(velocity[:, 0]) / 30,
                velocity[:, 1] / 30,
                sign * (sums_t / n - ts) * 5,
            )
        )
        return ok, unit, at, features * ok[:, None]

    pieces = []
    for span in (0.10, 0.20, 0.36):
        left, u, a, before = side(t.searchsorted(ts - span), t.searchsorted(ts), -1)
        right, v, b, after = side(
            t.searchsorted(ts, side="right"), t.searchsorted(ts + span, side="right"), 1
        )
        both = left & right
        pair = np.column_stack(
            (
                both,
                u * v,
                (u * v).sum(1),
                abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]),
                np.linalg.norm(a - b, axis=1),
                abs(a[:, 0] + b[:, 0]) / 12,
                (a[:, 1] + b[:, 1]) / 6,
            )
        )
        pieces.extend([before, after, pair * both[:, None]])
    return np.hstack(pieces).clip(-2, 2).astype(np.float32)


def load(key):
    tr = read(Path("data", key, "tr.json"))
    fr = read(Path("data", key, "fr.json"))
    pose = read(Path("data", key, "pose.json"))
    sources = [index(read_rows(Path("tracks", key + ext))) for ext in (".jsonl", ".frames")]
    pairs = {"base": (tr, fr)}
    for name in MODES:
        pairs[name] = tuple(dict(src[name + "-" + key], id=key) for src in sources)
    if tr["id"] != key or any(
        a[x] != tr[x]
        for a, _ in pairs.values()
        for x in ("camera", "frame_times_s", "video_sha256")
    ):
        raise ValueError("Different source")
    return pairs, pose


def extract(key):
    pairs, pose = load(key)
    timing = models()[0]
    out = {}
    for name, (track, frame) in pairs.items():
        p = pose if name in ("base", "motion", "player") else None
        motion = continuous(track, p, timing)
        out[name] = encode(track, frame, motion)
        out[name + "_dir"] = direction(track)
        out[name + "_hands"] = motion
    np.savez_compressed("features/" + key + ".npz", **out)


def inputs(features, mode, enhanced=True):
    width = 24 if mode in ("motion", "player") else 16
    parts = [features[name][:, :width] for name in ("base", mode)]
    if enhanced:
        parts += [features[name + "_dir"] for name in ("base", mode)]
    return np.hstack(parts)


def train(mode, skip=None, repeat=False):
    records = []
    hashes = set()
    for k in TRAIN:
        if k[0] == skip:
            continue
        folder = Path("data", k)
        hashes.add(read(folder / "tr.json")["video_sha256"])
        with np.load("features/" + k + ".npz") as f:
            records.append((inputs(f, mode), read(folder / "ref.json")))
    if len(hashes) != len(records):
        raise ValueError("Repeated training recording")
    name = mode if not skip else mode + "-except-" + skip
    if repeat:
        train_ensemble(records, Path("weights", name + "-repeat.npz"), range(734, 743))
    else:
        train_ensemble(records, Path("weights", name + ".npz"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("extract", "train"))
    p.add_argument("name")
    p.add_argument("--skip", choices=("p", "t", "v"))
    p.add_argument("--repeat", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.action == "train":
        train(args.name, args.skip, args.repeat)
    else:
        extract(args.name)
