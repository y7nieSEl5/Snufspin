"""Audit the final airborne requirement on held-out simulated returns with known contacts."""

import argparse
import json
from collections import Counter
from pathlib import Path

from contact_sequence import predict
from score import index, read_rows
from shot_attributes import receive
from shot_flights import assess, windows
from volley import features, intervals


def candidates(root, model):
    for row, track, signal in zip(
        read_rows(root / "check.jsonl"),
        read_rows(root / "check-input.jsonl"),
        read_rows(root / "scores-check/frames.jsonl"),
        strict=True,
    ):
        if not row["id"] == track["id"] == signal["id"]:
            raise ValueError("Different clips")
        track = dict(track, video_sha256="synthetic-" + str(track["id"]))
        for a, b, label in intervals(row):
            x = features(track, signal, a, b)
            if x is None:
                continue
            p = predict([(b, x)], model)[0][1]
            if p < 0.8:
                continue
            shot = next(
                windows(
                    track,
                    {
                        "id": track["id"],
                        "video_sha256": track["video_sha256"],
                        "hits": [{"time_s": a}, {"time_s": b}],
                    },
                )
            )
            if shot:
                yield shot, label, p, b - a


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("weights", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", type=Path)
    group.add_argument("--fits", type=Path)
    args = parser.parse_args()
    rows = candidates(args.root, json.loads(args.weights.read_text())["model"])
    if args.prepare:
        with args.prepare.open("x") as f:
            for shot, *_ in rows:
                print(json.dumps(shot, allow_nan=False), file=f)
    else:
        fits = index(read_rows(args.fits))
        counts = Counter()
        for shot, label, p, span in rows:
            assessment = assess(shot, fits[shot["id"]])
            accepted = receive(None, None, assessment, p, span)
            counts[assessment["method"], label, accepted] += 1
        print(counts)
