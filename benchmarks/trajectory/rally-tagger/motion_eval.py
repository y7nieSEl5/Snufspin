"""Compare optional swing support at fixed ball peaks. Never train on assisted marks."""

import argparse
import gzip
import itertools
import json
from pathlib import Path

import numpy as np

from contact_sequence import candidates, predict, select, support
from score import index, match_pairs, merge_ranges, read_rows
from sequence_eval import apply, metrics, september, train
from stroke_motion import racket_support


def adjacent(rows, name):
    total = correct = 0
    errors = []
    for r in rows:
        truth = r["truth"]
        calls = [t for t, _ in r[name]]
        pairs = dict(match_pairs(truth, calls, 0.1))
        errors.extend(abs(truth[i] - calls[j]) for i, j in pairs.items())
        spans = merge_ranges(r["live_s"])
        for i, (a, b) in enumerate(itertools.pairwise(truth)):
            if any(start <= a and b < stop for start, stop in spans):
                total += 1
                correct += int(i in pairs and i + 1 in pairs and pairs[i + 1] == pairs[i] + 1)
    return {
        "adjacent": correct,
        "within_live": total,
        "median_ms": round(1000 * float(np.median(errors)), 2) if errors else None,
    }


def compare(folder, dense):
    reports = index(r for p in sorted(dense.glob("*.jsonl")) for r in read_rows(p))
    old = index(
        r
        for name in ("tripod", "elevated")
        for r in read_rows(folder / "tracks" / (name + "-zoom.jsonl"))
    )
    with gzip.open(folder / "dev-rev50-176.json.gz") as f:
        dev = json.load(f)
    for row in dev:
        row["items"] = candidates(row["track"], row["frame"])
    review = []
    model = train(dev)
    september(folder, model)  # Validate assisted labels, video digests and frozen calls.
    for ref in read_rows(folder / "assisted/marks.jsonl"):
        key = ref["id"]
        base = folder / "tracks" / key
        track = json.loads((base / "contact-input.jsonl").read_text())
        frame = json.loads((base / "pred/frames.jsonl").read_text())
        (old[key],) = read_rows(folder / "tracks" / (key + "-players.jsonl"))
        review.append(
            dict(
                ref,
                key=key,
                suite="assisted",
                truth=ref["hits_s"],
                track=track,
                items=candidates(track, frame),
            )
        )
    for row in dev + review:
        current = (
            train([r for r in dev if r["suite"] != row["suite"]])
            if row["suite"] != "assisted"
            else model
        )
        k = row["key"]
        apply(row, current, old.get(k))
        pose = reports[k] if k in old else None
        ratings = predict(row["items"], current)
        dense_scores = racket_support(ratings, dict(row["track"], id=k), pose)
        row["racket"] = select(dense_scores)
        sparse_scores = support(ratings, row["motion"]) if pose else ratings
        row["both"] = select(
            [(t, min(a, b)) for (t, a), (_, b) in zip(sparse_scores, dense_scores, strict=True)]
        )
    groups = {
        "development": dev,
        "with_pose": [r for r in dev if r["key"] in old],
        "assisted": review,
    }
    return {
        name: {
            method: dict(
                metrics(rows, method), **(adjacent(rows, method) if name == "assisted" else {})
            )
            for method in ("context", "pose", "racket", "both")
        }
        for name, rows in groups.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("review", type=Path)
    p.add_argument("dense", type=Path)
    a = p.parse_args()
    print(json.dumps(compare(a.review, a.dense), indent=2))
