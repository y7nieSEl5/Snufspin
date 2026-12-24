"""Export every unmatched blended call for the BC and UD availability audit."""

import csv
from pathlib import Path

import numpy as np
import torch

from compete import predict
from holdout_score import LIVE, SEEDS, archive, candidates, model_pair, read


def export():
    scorer = archive()
    labels = {k: dict(r, hits_s=r["truth"]) for k, r in read(LIVE / "meta.json")["refs"].items()}
    with open("availability.csv") as fp:
        thresholds = {
            r["group"]: float(r["threshold"])
            for r in csv.DictReader(fp)
            if r["mode"] == "pooled" and r["model"] == "anchored" and r["group"] in ("bc", "ud")
        }
    with open("availability_clips.csv") as fp:
        expected = {
            r["key"]: int(r["anchored_extra"])
            for r in csv.DictReader(fp)
            if r["mode"] == "pooled" and r["group"] in thresholds
        }
    for group in ("bc", "ud"):
        frames = torch.load(Path(group) / "anchored-frames.pt", weights_only=True)
        models = [model_pair(group, s)[1] for s in SEEDS]
        for key, (truth, peaks) in candidates(scorer, labels, frames).items():
            calls = [(t, p) for t, p in peaks if p >= thresholds[group]]
            pairs = scorer.match_pairs(truth, [t for t, _ in calls], 0.1)
            matched = {j for _, j in pairs}
            found = {i for i, _ in pairs}
            assert len(calls) - len(matched) == expected.pop(key)
            trace = {}
            replay = predict(models, key, trace)
            np.testing.assert_allclose(
                replay["probabilities"], frames[key]["probabilities"], rtol=0, atol=0.0002
            )
            for j, (t, p) in enumerate(calls):
                if j in matched:
                    continue
                i = int(np.argmin(abs(np.array(truth) - t)))
                tick = round(t * 60)
                yield dict(
                    group=group,
                    key=key,
                    time_s=round(t, 6),
                    score=round(p, 5),
                    nearest_s=round(truth[i], 6),
                    offset_ms=round((t - truth[i]) * 1000),
                    nearest_already_matched=i in found,
                    **{
                        name: round(float(trace[name][tick, 0]), 5)
                        for name in ("anchor", "fragments", "weight")
                    },
                )
    assert not expected


if __name__ == "__main__":
    rows = list(export())
    with open("extras.csv", "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
