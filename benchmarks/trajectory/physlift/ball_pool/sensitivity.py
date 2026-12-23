"""Rescore saved, unmodified segment lists under stricter proximity and purity tests."""

import csv
from pathlib import Path
import numpy as np
from audit import cases, read


def first(side, labels, radius, purity):
    for rank, leg in enumerate(side["legs"], 1):
        count = sum(
            int(i) in labels and np.linalg.norm(labels[int(i)] - p) <= radius
            for i, p in leg.items()
        )
        if count >= max(3, purity * len(leg)):
            return rank
    return 0


if __name__ == "__main__":
    report = read(Path("audit.json"))
    windows = cases()
    with open("retention.csv", "w", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(
            [
                "case",
                "source",
                "visible",
                "nearby",
                "at_contact",
                "first_before",
                "first_after",
            ]
        )
        for source in report["report"]:
            for radius, purity, shift in [
                (12, 0.5, 0),
                (8, 0.5, 0),
                (12, 0.75, 0),
                (12, 0.5, 80),
                (12, 0.5, -80),
            ]:
                ranks = []
                for key, rows in windows.items():
                    labels = {
                        int(r["frame"]): np.array(
                            [float(r["x"]) + shift, float(r["y"])]
                        )
                        for r in rows
                        if r["status"] == "visible"
                    }
                    item = report["results"][key][source]
                    pair = [
                        first(item[s], labels, radius, purity)
                        for s in ("before", "after")
                    ]
                    ranks.append(pair)
                    if (radius, purity, shift) == (12, 0.5, 0):
                        out.writerow(
                            [
                                key,
                                source,
                                len(labels),
                                item["frames"],
                                item["center"],
                                *pair,
                            ]
                        )
                sides = np.count_nonzero(ranks)
                both = sum(map(all, ranks))
                if (radius, purity, shift) == (12, 0.5, 0):
                    assert report["report"][source]["8"] == [sides, both]
                print(source, radius, purity, shift, sides, both)
