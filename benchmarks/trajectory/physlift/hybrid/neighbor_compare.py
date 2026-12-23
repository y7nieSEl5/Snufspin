"""Matched decoy/weight experiment and same-threshold timing comparisons."""

import csv
from pathlib import Path

import numpy as np
import torch

from holdout_score import LIVE, archive, candidates, matched, read as read_json


def read(root, name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


def verify_inputs(root):
    for row in read(root, "neighbor_exposure.csv"):
        name = f"hy-{row['index']}.npz"
        with np.load(root / name) as augmented, np.load(root / "plain" / name) as clean:
            for field in ("y", "known"):
                np.testing.assert_array_equal(augmented[field], clean[field])
            changed = np.any(augmented["anchor"] != clean["anchor"])
            assert changed == (row["latched"] == "True"), name


def d4_curve(folder, arm, operating_threshold):
    scorer = archive()
    ref = read_json(LIVE / "meta.json")["refs"]["d4"]
    frame = torch.load(folder / "ud/anchored-frames.pt", weights_only=True)["d4"]
    points = candidates(scorer, {"d4": dict(ref, hits_s=ref["truth"])}, {"d4": frame})
    for cut in sorted({0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, operating_threshold}):
        found, calls = matched(scorer, points, cut)
        yield dict(
            arm=arm,
            threshold=cut,
            operating=cut == operating_threshold,
            matches=len(found),
            extra=calls - len(found),
        )


def compare():
    root = Path(".")
    verify_inputs(root)
    results = []
    curves = []
    for arm in ("plain-12", "plain-4", "neighbor-12", "neighbor-4"):
        folder = root if arm == "neighbor-4" else root / arm
        metrics = {
            r["group"]: r
            for r in read(folder, "neighbor.csv")
            if r["mode"] == "pooled" and r["model"] == "anchored"
        }
        contacts = read(folder, "neighbor_contacts.csv")
        counts = read(folder, "neighbor_offsets.csv")
        review = read(folder, "neighbor_review.csv")
        adjacent = [r for r in review if r["bucket"] == "2"]
        peak = metrics["all"]
        curves.extend(d4_curve(folder, arm, float(metrics["ud"]["threshold"])))
        common = [c for c in contacts if all(c[n + "_s"] for n in ("raw", "full", "refined"))]
        for name in ("raw", "full", "refined"):
            matches = sum(int(r[name + "_matches"]) for r in counts)
            extra = sum(int(r[name + "_extra"]) for r in counts)
            row = dict(
                arm=arm,
                timing=name,
                matches=matches,
                extra=extra,
                f1=2 * matches / (690 + matches + extra),
                shared_hits=len(common),
                median_error_ms=np.median(
                    [1000 * abs(float(c[name + "_s"]) - float(c["ref_s"])) for c in common]
                ),
                d4_matches=sum(bool(c[name + "_s"]) for c in contacts if c["key"] == "d4"),
                ud_threshold=metrics["ud"]["threshold"],
                adjacent_recurring="",
                downtime_recurring="",
                ap="",
            )
            if name == "refined":
                assert (matches, extra) == (int(peak["matches"]), int(peak["extra"]))
                row.update(
                    adjacent_recurring=sum(bool(r["extra_nearby_s"]) for r in adjacent),
                    downtime_recurring=sum(
                        bool(r["extra_nearby_s"]) for r in review if r["bucket"] == "1"
                    ),
                    ap=peak["ap"],
                )
            results.append(row)
    for file, rows in [("neighbor_comparison.csv", results), ("neighbor_d4.csv", curves)]:
        with open(file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    compare()
