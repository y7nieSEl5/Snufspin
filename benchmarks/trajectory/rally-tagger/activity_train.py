"""Matched ball-only controls and partial-label training for tennis activities."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from activity_model import HZ, LIVE, STATES, Activity, features, losses, targets
from score import read_rows


def examples(root, name):
    real = name == "real"
    source = root.parent / "abcd/reviewed-final/train.jsonl" if real else root / f"{name}.jsonl"
    tracks = source if real else root / f"{name}-input.jsonl"
    rows = zip(
        read_rows(source),
        read_rows(tracks),
        read_rows(root / f"scores-{name}/frames.jsonl"),
        strict=True,
    )
    result = []
    for truth, track, frame in rows:
        if truth["id"] != track["id"]:
            raise ValueError("Wrong activity source")
        x, _ = features(track, frame)
        y, z = targets(truth, len(x), real)
        result.append((x, y, z))
    return result


def batch(rows, device):
    lengths = torch.tensor([len(x) for x, _, _ in rows], device=device)
    x, y, z = [
        pad_sequence([torch.from_numpy(a) for a in col], batch_first=True, padding_value=pad).to(
            device
        )
        for col, pad in zip(zip(*rows), (0, -1, 0))
    ]
    return x, y, z, torch.arange(x.shape[1], device=device)[None, :] < lengths[:, None]


def windows(data, count, rng):
    idx = rng.permutation(len(data))
    for start in range(0, len(idx), count):
        yield [data[i] for i in idx[start : start + count]]


def step(model, opt, rows, device, joint, binary, augment, rng):
    x, y, z, mask = batch(rows, device)
    if binary:
        y = torch.where((y >= 0) & (y < len(STATES)), len(STATES) + (y >= LIVE).long(), y)
    if augment:
        # Suppress continuous regions regardless of the true state. Do not teach
        # the network that missing observations imply the ball is dead.
        for j, (obs, _, _) in enumerate(rows):
            if rng.random() < 0.6:
                x[j, :, 0] *= rng.uniform(0.25, 0.9)
                for _ in range(1 + len(obs) // 100):
                    i = rng.integers(len(obs))
                    x[j, i : i + rng.integers(2, 26)] = 0
    opt.zero_grad(set_to_none=True)
    state, event = losses(model(x, mask), y, z)
    objective = state + (0.2 if joint else 0) * event
    objective.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()


@torch.no_grad()
def report(model, data, device):
    model.eval()
    confusion = np.zeros((len(STATES), len(STATES)), dtype=int)
    prob, actual = [], []
    for rows in windows(data, 32, np.random.default_rng(0)):
        x, y, _z, mask = batch(rows, device)
        scores = model(x, mask)[mask][:, : len(STATES)].softmax(-1).cpu().numpy()
        labels = y[mask].cpu().numpy()
        np.add.at(confusion, (labels, scores.argmax(1)), 1)
        prob.extend(scores[:, LIVE:].sum(1))
        actual.extend(labels >= LIVE)
    prob, actual = np.array(prob), np.array(actual)
    return {
        "confusion": confusion.tolist(),
        "micro": float(confusion.trace() / confusion.sum()),
        "live_recall": float((prob[actual] >= 0.5).mean()),
        "dead_recall": float((prob[~actual] < 0.5).mean()),
    }


def train(root, dest, seed, device):
    dest.mkdir()
    dev, check, real, train = [examples(root, k) for k in ("dev", "check", "real", "train")]
    results = {}
    for name in ("binary", "activity", "robust", "joint", "binary-joint"):
        rng = np.random.default_rng(seed)
        drops = np.random.default_rng(seed + 1)
        torch.manual_seed(seed)
        model = Activity().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
        joint = name.endswith("joint")
        binary = name.startswith("binary")

        def save(label, model=model):
            results[label] = {
                k: report(model, data, device) for k, data in (("dev", dev), ("check", check))
            }
            torch.save(
                {
                    "states": STATES,
                    "hz": HZ,
                    "model": model.state_dict(),
                    "name": label,
                    "seed": seed,
                },
                dest / f"{label}.pt",
            )
            print(
                label,
                {k: round(v, 4) for k, v in results[label]["check"].items() if k != "confusion"},
                flush=True,
            )

        for epoch in range(12):
            model.train()
            for rows in windows(train, 32, rng):
                step(
                    model,
                    opt,
                    rows,
                    device,
                    joint,
                    binary,
                    (joint or name == "robust"),
                    drops,
                )
        save(name)
        if joint or name == "robust":
            opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
            model.train()
            for _ in range(48):
                rows = [train[i] for i in rng.integers(len(train), size=12)]
                for x, y, z in real:
                    start = rng.integers(max(1, len(x) - 240 + 1))
                    rows.append(
                        (x[start : start + 240], y[start : start + 240], z[start : start + 240])
                    )
                step(model, opt, rows, device, joint, binary, False, drops)
            save(name + "-real")
    (dest / "synthetic.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--seed", type=int, default=801)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    train(args.root.resolve(), args.dest, args.seed, args.device)
