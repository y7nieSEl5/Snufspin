"""Estimate no bounce between two contacts. Train only on simulated activity sessions."""

import argparse
import json
from pathlib import Path

import numpy as np

from contact_sequence import fit, predict
from score import read_rows


def features(track, signal, a, b):
    span = b - a
    if not 0.28 <= span <= 2.5:
        return None
    t = np.asarray(track["frame_times_s"])
    i, j = t.searchsorted([a + 0.07, b - 0.07])
    events = np.asarray(signal["probabilities"][i:j])
    if len(events) < 4:
        return None
    # The observed path can be fragmented. Neither a missed bounce nor a
    # missing ball alone is positive evidence of a volley.
    samples = [s for s in track["samples"] if a < s["time_s"] < b]
    if len(samples) < 7:
        return None
    u = np.array([s["time_s"] for s in samples])
    dt = np.diff(u)
    if np.max(np.diff(np.r_[a, u, b])) > min(0.30, span * 0.4):
        return None
    camera = track["camera"]
    uv = (np.array([s["pixel"] for s in samples]) - camera["principal_px"]) / camera["focal_px"]
    ray = np.c_[uv, np.ones(len(uv))] @ camera["world_to_camera"]
    el = np.arctan2(ray[:, 2], np.linalg.norm(ray[:, :2], axis=1))
    v = np.diff(el) / dt
    valid = (dt < 0.085) & (abs(v) < 2)
    if valid.sum() < 4:
        return None
    change = np.minimum(-v[:-1], v[1:])[valid[:-1] & valid[1:]]
    peak = events[:, 1].argmax()
    return np.array(
        [
            span,
            events[peak, 1],
            np.mean(events[:, 1]),
            events[:, 0].max(),
            events[:, 2].max(),
            peak / len(events),
            np.max(change, initial=0),
            *np.quantile(v[valid], [0.1, 0.5, 0.9]),
            *np.quantile(el, [0.1, 0.9]),
        ]
    )


def intervals(row):
    # Restrict evaluation to consecutive returns in one point. A serve or
    # feed that starts the next point does not return the preceding ball.
    hit = None
    bounces = 0
    for event in row["events"]:
        if event["kind"] == "net":
            hit = None
        elif event["kind"] == "bounce":
            bounces += 1
        elif event["kind"] == "hit":
            t = event["time_s"]
            if hit is not None and not any(
                hit < s <= t and state not in ("rally", "delayed_return")
                for s, state in row["states"]
            ):
                yield hit, t, int(not bounces)
            hit = t
            bounces = 0


def collect(root, split):
    all_y = []
    x, y = [], []
    for row, track, signal in zip(
        read_rows(root / (split + ".jsonl")),
        read_rows(root / (split + "-input.jsonl")),
        read_rows(root / ("scores-" + split) / "frames.jsonl"),
        strict=True,
    ):
        if not row["id"] == track["id"] == signal["id"]:
            raise ValueError("Different clips")
        for a, b, label in intervals(row):
            all_y.append(label)
            value = features(track, signal, a, b)
            if value is not None:
                x.append(value)
                y.append(label)
    return (
        np.array(x),
        np.array(y),
        {
            "intervals": len(all_y),
            "volleys": sum(all_y),
            "eligible": len(y),
            "eligible_volleys": sum(y),
        },
    )


def run(root, output):
    x, y, counts = collect(root, "train")
    model = fit(x, y)
    results = {"train": counts}
    for split in ("dev", "check"):
        x, y, stats = collect(root, split)
        p = np.array([v for _, v in predict(enumerate(x), model)])
        for key, mask in [
            ("volley", p >= 0.8),
            ("bounced", p <= 0.2),
            ("unclear", (p > 0.2) & (p < 0.8)),
        ]:
            stats[key] = {"calls": int(mask.sum()), "actual_volleys": int(y[mask].sum())}
        results[split] = stats
    print(results)
    with output.open("x") as f:
        json.dump({"model": model, "results": results}, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)
