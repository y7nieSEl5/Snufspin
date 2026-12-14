"""Learn to rank native motion peaks using positive and competing stereo candidates."""

import argparse

import numpy as np
import torch
from torch import nn

from adapt_score import cache_for, camera
from impact_motion import read
from impact_peaks import DEST
from impact_transit import evidence, votes
from motion_support import recover
from reproject import write
from stereo_audit import replace
from track_paths import associate
from wasb_adapt import AUDIT, CHECK, REVIEW, TRAIN, load, video_row

ROOT = DEST / "rank"


def features(times, frames, motion, limit=14):
    pts = evidence(frames, motion, limit)
    xy = pts[:, :, :2]
    saliency = pts[:, :, 2] / 100
    hit = pts[:, :, 3]
    active = (hit + saliency) > 0
    # A player tends to produce many nearby responses. A flying ball is often isolated.
    dx = xy[:, :, None] - motion[:, None, :, :2]
    distance = np.sum(dx**2, axis=-1)
    distance[(distance < 6**2) | (motion[:, None, :, 2] < 12)] = np.inf
    nearest = np.sqrt(np.min(distance, axis=2)).clip(0, 120) / 120
    density = (distance < 65**2).sum(2).clip(0, 8) / 8
    result = [saliency, hit, nearest, density]
    for span in (4, 6, 8):
        support = votes(times, pts, span)
        result.extend([support / 3, (support > 0).astype(float)])
    # Nearby evidence in adjacent frames. Use a longer interval as a stationary-background cue.
    for delta in (1, 4, 12):
        neighbors = []
        for shift in [-delta, delta]:
            idx = np.arange(len(times)) + shift
            safe = idx.clip(0, len(times) - 1)
            dist = np.sum((xy[:, :, None] - xy[safe, None]) ** 2, axis=-1)
            dist[
                ~(active[safe, None, :] & (safe == idx)[:, None, None]).repeat(xy.shape[1], axis=1)
            ] = np.inf
            nearest = np.sqrt(np.min(dist, axis=2))
            neighbors.append(
                np.stack(
                    [
                        np.minimum(nearest / (delta * 20), 1),
                        np.exp(-nearest / 6),
                        np.sum(dist < (delta * 20) ** 2, axis=2).clip(0, 6) / 6,
                    ],
                    axis=2,
                )
            )
        result.extend(np.moveaxis(np.mean(neighbors, axis=0), -1, 0))
    return xy, np.stack(result, axis=-1).astype(np.float32), active


def candidates(key, blind=False):
    _, row = video_row(key)
    cache = cache_for(key)
    if row["video_sha256"] != cache["video_sha256"]:
        raise ValueError("Unmatched WASB video")
    frames = cache["blobs"]
    if blind:
        return row, cache, features(row["frame_times_s"], [[] for _ in frames], read(row), 20)
    return row, cache, features(row["frame_times_s"], frames, read(row))


def model():
    return nn.Sequential(
        nn.Linear(19, 24),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(24, 12),
        nn.SiLU(),
        nn.Linear(12, 1),
    )


def training(key, blind=False):
    if key not in TRAIN:
        raise ValueError("February only")
    _, _, (xy, x, valid) = candidates(key, blind)
    labels = load(AUDIT / "full" / f"{key}-proxy.json")[0]
    i = list(map(int, labels))
    distance = np.linalg.norm(xy[i] - np.array(list(labels.values()))[:, None], axis=-1)
    keep = valid[i] & ((distance <= 10) | (distance > 24))
    return x[i][keep], (distance[keep] <= 10).astype(np.float32)


def train(blind=False):
    torch.manual_seed(1209)
    X, Y = zip(*(training(k, blind) for k in TRAIN), strict=True)
    x = torch.from_numpy(np.concatenate(X))
    y = torch.from_numpy(np.concatenate(Y))
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.01)
    for _ in range(500):
        i = torch.randint(len(x), (512,))
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[i]).flatten(), y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    print("training", len(y), int(y.sum()), flush=True)
    dest = DEST / "native" if blind else ROOT
    dest.mkdir(exist_ok=True)
    with (dest / "rank.pt").open("xb") as f:
        torch.save(net.state_dict(), f)


def rank(net, times, frames, motion):
    xy, x, valid = features(times, frames, motion)
    return scores(net, xy, x, valid)


@torch.inference_mode()
def scores(net, xy, x, valid):
    prob = net(torch.from_numpy(x)).squeeze(-1).sigmoid().numpy()
    return [
        [
            [*positions[j].tolist(), float(p[j])]
            for j in np.argsort(-p)[:3]
            if ok[j] and p[j] >= 0.03
        ]
        for positions, p, ok in zip(xy, prob, valid, strict=True)
    ]


def variants(row, cache, raw, cutoffs=(0.15, 0.5, 0.85)):
    size = row["camera"]["image_size_px"]
    times = row["frame_times_s"]
    weak = [a + b + c for a, b, c in zip(raw, cache["weak"], cache["blobs"], strict=True)]
    for cutoff in cutoffs:
        strong = [[v for v in frame if v[2] >= cutoff][:2] for frame in raw]
        prior = {i: f[0][:2] for i, f in enumerate(strong) if f}
        path = associate(times, strong, prior, size)
        yield f"r{int(100 * cutoff)}", path
        yield f"rx{int(100 * cutoff)}", recover(times, path, weak, True)


def load_net(root=ROOT):
    net = model()
    net.load_state_dict(torch.load(root / "rank.pt", map_location="cpu", weights_only=True))
    return net.eval()


def assemble(net, key):
    row, cache, pts = candidates(key)
    lens = camera(key, row)
    raw = scores(net, *pts)
    records = []
    for name, path in variants(row, cache, raw):
        fixed = lens.path(path) if lens and lens.d.size else path
        records.append(dict(replace(row, fixed), id=key + "-" + name))
    print(key, [len(r["samples"]) for r in records], flush=True)
    write(ROOT / f"{key}.jsonl", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "assemble"))
    p.add_argument("--keys", nargs="+", choices=CHECK + REVIEW)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.action == "train":
        train()
    else:
        net = load_net()
        for k in a.keys or CHECK + REVIEW:
            assemble(net, k)
