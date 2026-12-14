"""Check assisted hit overlap and sensitivity to timing and pose cadence without stroke labels."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from score import index, match_pairs, read_rows
from shot_attributes import single
from stroke_motion import evidence, profiles, stroke
from swing_path import path as wrist_path
from swing_path import revise


def check(review, predictions):
    stats = defaultdict(Counter)
    refs = index(read_rows(review / "assisted/marks.jsonl"))
    for k, ref in refs.items():
        row = single(predictions / (k + ".jsonl"))
        track = single(review / "tracks" / k / "gap-only.jsonl")
        dense = single(review / "attributes/dense" / (k + "-pose.jsonl"))
        sparse = single(review / "tracks" / (k + "-players.jsonl"))
        if (
            not row["id"] == track["id"] == k
            or not row["video_sha256"] == track["video_sha256"] == ref["video_sha256"]
        ):
            raise ValueError("Mismatched source")
        shots = row["shots"]
        times = [s["time_s"] for s in shots]
        matched = {j for _, j in match_pairs(ref["hits_s"], times, 0.1)}
        for i, s in enumerate(shots):
            key = "matched" if i in matched else "unmatched"
            stats[key][s["stroke"] or "unknown"] += 1
            stats["spin"][s["spin"] or "unknown"] += 1
            if "spin_source" in s:
                stats["source"][s["spin_source"] or "unknown"] += 1
                stats[key + "_spin"][
                    s["spin"] or ("tentative " + s["spin_hint"] if s["spin_hint"] else "unknown")
                ] += 1
                prev = s["previous_stroke"]
                if prev != s["stroke"]:
                    stats[key + "_changes"][
                        "swapped"
                        if prev and s["stroke"]
                        else "added"
                        if s["stroke"]
                        else "withheld"
                    ] += 1
            stats["receive"][s["receive"] or "unknown"] += 1
        for name, pose, offset in [
            ("reference", dense, 0),
            ("earlier", dense, -0.05),
            ("later", dense, 0.05),
            ("sparse", sparse, 0),
        ]:
            records = evidence(track, pose, [t + offset for t in times])
            hands, _ = profiles(records)
            for s, r in zip(shots, records, strict=True):
                hand = hands.get(r["track_id"]) if r else None
                pred = stroke(r, hand)
                if row.get("swing_path"):
                    pred = revise(pred, wrist_path(pose, s["time_s"] + offset, r, hand))
                if name == "reference" and pred != s["stroke"]:
                    raise ValueError("Could not replay dense stroke")
                if pred:
                    stats[name]["classified"] += 1
                    if s["stroke"]:
                        stats[name]["overlap"] += 1
                        stats[name]["same_stroke_and_player"] += int(
                            pred == s["stroke"] and r["track_id"] == s["track_id"]
                        )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.review, args.predictions), indent=2))
