"""Compact aggregate evidence, without private labels, weights or predictions."""

import csv
import json
from pathlib import Path

from train import GROUPS


def summary():
    for seed in (731, 732, 733):
        results = json.loads(Path(str(seed), "results.json").read_text())
        for arm in "ABCDEFG":
            r = results[arm]
            assert r["hits"] == 690 and r["inactive_s"] > 0
            yield {
                "seed": seed,
                "arm": arm,
                **{
                    k: r[k]
                    for k in (
                        "tp",
                        "extra",
                        "precision",
                        "recall",
                        "f1",
                        "at20",
                        "fp_min",
                        "ms_per_frame",
                    )
                },
                "correct_of_73": r["review"]["correct"] if arm != "A" else "",
                "one_side_of_3": r["review"]["1sided_hit"],
                "hidden_of_2": r["review"]["hidden_hit"],
                **{g + "_f1": r["groups"][g]["f1"] for g in GROUPS},
            }


if __name__ == "__main__":
    data = list(summary())
    with open("pilot.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
