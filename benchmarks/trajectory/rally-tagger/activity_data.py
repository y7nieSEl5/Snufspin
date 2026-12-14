"""Prepare anonymous, label-free observations for the frozen event detector."""

import argparse
import json
from pathlib import Path

import numpy as np

from score import read_rows


def training_masks(source):
    # Sample visibility, not ground-truth misses. Keep elapsed gaps, including
    # any periods where the ball is off the court. Never sample across splits.
    masks = []
    for row in read_rows(source):
        if row["recording"] not in {"02_27_2026", "03_06_2026"}:
            raise ValueError("Expected training dates only")
        times = np.array(row["frame_times_s"])
        seen = np.isin(times, [s["time_s"] for s in row["samples"]])
        for a, b in row["coverage_s"]["hit"]:
            mask = (times >= a) & (times <= b)
            masks.append((times[mask] - a, seen[mask]))
    if not masks:
        raise ValueError("Missing training tracks")
    return masks


def observations(row, masks, rng):
    fps = row["fps"]
    times = np.arange(int(np.ceil(row["duration_s"] * fps))) / fps
    samples = {}
    for s in row["samples"]:
        i = min(round(s["time_s"] * fps), len(times) - 1)
        samples[i] = s["pixel"]
    # A mixture keeps lightly corrupted examples and replays intermittent
    # training-track visibility on others. Never condition dropout on activity.
    if rng.random() < 0.65:
        start = rng.uniform(0, 4)
        while start < times[-1]:
            t, seen = masks[rng.integers(len(masks))]
            width = min(rng.uniform(0.3, 3.0), t[-1])
            offset = rng.uniform(0, t[-1] - width)
            idx = np.flatnonzero((times >= start) & (times < start + width))
            for i, valid in zip(idx, seen[np.searchsorted(t, times[idx] - start + offset)]):
                if not valid:
                    samples.pop(i, None)
            start += width + rng.uniform(0.2, 4.0)
    return {
        "id": row["id"],
        "camera": row["camera"],
        "frame_times_s": times.tolist(),
        "samples": [{"time_s": times[i], "pixel": p} for i, p in samples.items()],
    }


def prepare(root, real):
    masks = training_masks(real)
    gaps = np.concatenate([np.diff(t[v]) for t, v in masks])
    print(
        "Training coverage seconds, occupancy, gap quantiles (50/90/99%)",
        sum(t[-1] for t, _ in masks),
        np.concatenate([v for _, v in masks]).mean(),
        np.quantile(gaps, [0.5, 0.9, 0.99]),
    )
    for seed, name in enumerate(("train", "dev", "check"), 701):
        rng = np.random.default_rng(seed)
        total = frames = measured = 0
        with (root / f"{name}-input.jsonl").open("x") as out:
            for row in read_rows(root / f"{name}.jsonl"):
                inputs = observations(row, masks, rng)
                total += row["duration_s"]
                frames += len(inputs["frame_times_s"])
                measured += len(inputs["samples"])
                print(json.dumps(inputs, allow_nan=False, separators=(",", ":")), file=out)
        print(name, "hours, frames, occupancy", total / 3600, frames, measured / frames)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("real_train", type=Path)
    args = p.parse_args()
    prepare(args.root, args.real_train)
