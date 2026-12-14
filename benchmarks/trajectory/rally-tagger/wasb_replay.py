"""Block bootstrap of paired WASB errors and component masses, training games only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from score import read_rows

GAMES = {f"game{i}-clip{j}" for i in (1, 2) for j in (1, 2)}


def capture(root, cache):
    from fresh_batch import candidates

    cache.mkdir()
    for key in sorted(GAMES):
        track = json.loads((root / "wasb" / f"{key}.json").read_text())
        info = {"times": track["timestamps_s"], "video_sha256": track["video_sha256"]}
        candidates(root / "clips" / f"{key}.mkv", info, cache / f"{key}.json")


def mass(blobs, pixel):
    # Never assign a score from an unrelated or interpolated candidate.
    return next(
        (m for x, y, m in blobs if abs(x - pixel[0]) < 0.001 and abs(y - pixel[1]) < 0.001), 0.0
    )


def profile(rows, clips, cache):
    blocks = []
    errors = []
    for r in rows:
        key = r["id"]
        if key not in GAMES or r["recording"] != key.split("-")[0]:
            raise ValueError("Training games only")
        src = json.loads((cache / f"{key}.json").read_text())
        times = r["frame_times_s"]
        if (
            src["video_sha256"] != r["video_sha256"]
            or len(times) != len(src["blobs"])
            or src["spacing"] != 1
        ):
            raise ValueError("Mismatched WASB cache")
        with (clips / f"{key}.labels.csv").open(newline="") as f:
            truth = {
                int(Path(d["file name"].strip()).stem): [
                    float(d[k]) for k in ("x-coordinate", "y-coordinate")
                ]
                for d in csv.DictReader(f)
                if d["visibility"].strip() == "1"
            }
        size = np.asarray(r["camera"]["image_size_px"])
        for group in np.split(sorted(truth), np.where(np.diff(sorted(truth)) > 1)[0] + 1):
            block = []
            for i in group:
                p = src["selected"].get(str(i))
                m = mass(src["blobs"][i], p) if p is not None else 0
                if p is not None and m <= 0:
                    raise ValueError("Selected component missing")
                delta = np.subtract(p, truth[i]) if m else np.zeros(2)
                errors.append([m, np.linalg.norm(delta)])
                block.append([times[i] - times[group[0]], *list(delta / size), m])
            if block:
                blocks.append(block)
    m, e = np.array(errors).T
    print("visible, missed, >=20px", len(e), sum(m == 0), sum(e >= 20))
    for mask in [m > 0, (m > 0) & (m < 4), m >= 4]:
        if mask.any():
            print(
                "n, mass and pixel error p50/p90",
                sum(mask),
                np.quantile(m[mask], [0.5, 0.9]),
                np.quantile(e[mask], [0.5, 0.9]),
            )
    return blocks


def replay(row, blocks, rng):
    """Stress test on top of generator jitter. Preserve source cadence and signed residuals."""
    if not row["samples"]:
        return row
    t = np.array([s["time_s"] for s in row["samples"]])
    size = np.array(row["camera"]["image_size_px"])
    # Sample a visible exposure uniformly, then follow its contiguous block.
    ends = np.cumsum(list(map(len, blocks)))
    samples = []
    at = 0
    while at < len(t):
        j = rng.integers(ends[-1])
        b = ends.searchsorted(j, side="right")
        start = j - (ends[b - 1] if b else 0)
        seq = np.asarray(blocks[b])[start:]
        rel = seq[:, 0] - seq[0, 0]
        until = t.searchsorted(t[at] + min(0.6, rel[-1] + 1e-6))
        grid = np.searchsorted((rel[1:] + rel[:-1]) / 2, t[at:until] - t[at])
        for s, (_, dx, dy, m) in zip(row["samples"][at:until], seq[grid], strict=True):
            if m:
                p = s["pixel"] + size * (dx, dy)
                if (p >= 0).all() and (p < size).all():
                    samples.append(dict(s, pixel=p.tolist(), mass=float(m)))
        at = until
    return dict(row, samples=samples)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--capture", action="store_true")
    args = p.parse_args()
    if args.capture:
        capture(args.root, args.cache)
    blocks = profile(read_rows(Path("../inputs/train-real.jsonl")), args.root / "clips", args.cache)
    with args.output.open("x") as f:
        json.dump(blocks, f, allow_nan=False)
