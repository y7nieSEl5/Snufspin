"""Aggregate activity errors, including sustained false play in annotated pauses."""

from collections import Counter
from pathlib import Path

import numpy as np

from activity_eval import suites
from activity_model import HZ, features
from score import index, read_rows


def audit():
    for suite, base, labels, guard, keys in suites(Path("..")):
        if not guard:
            continue
        rows = index(read_rows(base / "tracks.jsonl"))
        scores = index(read_rows(base / "combined/v5b-real/B/frames.jsonl"))
        for name in ("activity", "joint-real"):
            predictions = index(read_rows(Path(f"report-801/{suite}-{name}.jsonl")))
            for key in keys:
                x, _duration = features(rows[key], scores[key])
                t = (np.arange(len(x)) + 0.5) / HZ
                pred = predictions[key]
                for label in ("live_s", "downtime_s"):
                    inside = np.any([(t >= a) & (t < b) for a, b in labels[key][label]], axis=0)
                    if not np.any(inside):
                        continue
                    xx = x[inside]
                    counts = Counter()
                    for a, b, s in pred["states"]:
                        counts[s] += int(np.sum(inside & (t >= a) & (t < b)))
                    print(
                        name,
                        key,
                        label,
                        np.round(
                            [
                                xx[:, 0].mean(),
                                xx[:, 1].mean(),
                                (xx[:, 3] > 0.5).mean(),
                                (xx[:, 9] > 0.2).mean(),
                                (xx[:, 10] > 0.2).mean(),
                                (np.array(pred["live"])[inside] < 0.05).mean(),
                            ],
                            3,
                        ).tolist(),
                        [(s, round(n / HZ, 1)) for s, n in counts.most_common(4)],
                    )


if __name__ == "__main__":
    audit()
