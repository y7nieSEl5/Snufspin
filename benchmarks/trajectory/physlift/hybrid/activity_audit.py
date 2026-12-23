"""Same-threshold offset ablation and one-to-one replay of the preclassified errors."""

import csv
from pathlib import Path

import torch

from holdout_score import GROUPS, LIVE, archive, candidates, read


def audit():
    scorer = archive()
    labels = {k: dict(r, hits_s=r["truth"]) for k, r in read(LIVE / "meta.json")["refs"].items()}
    with open("activity.csv") as f:
        cuts = {
            r["group"]: float(r["threshold"])
            for r in csv.DictReader(f)
            if r["mode"] == "pooled" and r["model"] == "anchored" and r["group"] in GROUPS
        }
    with open("availability_fp_review.csv") as f:
        reviewed = list(csv.DictReader(f))
    counts = []
    contacts = []
    for g in GROUPS:
        frames = torch.load(Path(g) / "anchored-frames.pt", weights_only=True)
        for k, frame in frames.items():
            raw = dict(
                frame,
                probabilities=[
                    [p, b]
                    for p, (_, b) in zip(frame["raw_hit"], frame["probabilities"], strict=True)
                ],
            )
            row = dict(group=g, key=k)
            paired = {}
            for name, prediction in [("raw", raw), ("refined", frame)]:
                truth, peaks = candidates(scorer, labels, {k: prediction})[k]
                times = [t for t, p in peaks if p >= cuts[g]]
                pairs = scorer.match_pairs(truth, times, 0.1)
                paired[name] = {i: times[j] for i, j in pairs}
                found = {i for i, _ in pairs}
                used = {j for _, j in pairs}
                row.update(
                    {
                        name + "_matches": len(found),
                        name + "_extra": len(times) - len(found),
                    }
                )
                if name == "refined":
                    old = [r for r in reviewed if r["key"] == k]
                    extras = [t for j, t in enumerate(times) if j not in used]
                    matches = dict(
                        scorer.match_pairs([float(r["time_s"]) for r in old], extras, 0.18)
                    )
                    for i, r in enumerate(old):
                        r["extra_nearby_s"] = extras[matches[i]] if i in matches else ""
                        r["nearest_label_found"] = any(
                            abs(truth[j] - float(r["nearest_s"])) < 1e-5 for j in found
                        )
            for i, ref in enumerate(truth):
                contacts.append(
                    dict(
                        group=g,
                        key=k,
                        ref_s=ref,
                        raw_s=paired["raw"].get(i, ""),
                        refined_s=paired["refined"].get(i, ""),
                    )
                )
            counts.append(row)
    for name, rows in [
        ("activity_offsets", counts),
        ("activity_review", reviewed),
        ("activity_contacts", contacts),
    ]:
        with open(name + ".csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    audit()
