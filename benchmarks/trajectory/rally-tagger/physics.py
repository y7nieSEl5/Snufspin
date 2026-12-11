"""Compare landing estimates for matched synthetic hits with oracle windows."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from score import index, match_pairs, read_rows


def windows(row, calls):
    """Yield the exact hit-to-next-contact track for each matched first bounce."""
    events = row["events"]
    indices = [i for i, e in enumerate(events) if e["kind"] == "hit"]
    pairs = match_pairs([events[i]["time_s"] for i in indices],
                        [c["time_s"] for c in calls], 0.1)
    for hit, prediction in pairs:
        start = indices[hit]
        end = indices[hit + 1] if hit + 1 < len(indices) else len(events)
        following = events[start + 1:end]
        if not following or following[0]["kind"] != "bounce":
            continue  # Volleyed before landing or intercepted by the net.
        t = events[start]["time_s"]
        stop = min(events[end]["time_s"] if end < len(events) else math.inf,
                   following[1]["time_s"] if len(following) > 1 else math.inf)
        samples = [s for s in row["samples"] if t <= s["time_s"] < stop]
        yield calls[prediction]["id"], t, following[0]["position_m"][:2], samples


def prepare(reference, directory):
    calls = index(read_rows(directory / "events.jsonl"))
    with (directory / "oracle-shots.jsonl").open("x") as output, \
            (directory / "landings.jsonl").open("x") as labels:
        for row in read_rows(reference):
            hits = calls.pop(row["rally_id"])["hits"]
            for key, start, landing, samples in windows(row, hits):
                # Keep the original noisy pixels. The second control also knows
                # which observations belong to the live ball. Neither receives
                # any bounce mark, world coordinate, or simulated velocity.
                eligible = []
                for kind in ("bounds", "clean"):
                    ds = [dict(time_s=s["time_s"] - start, pixel=s["pixel"])
                          for s in samples if kind == "bounds" or (s["clean"] and s["phase"] != "dead")]
                    if len(ds) < 2:
                        continue
                    eligible.append(kind)
                    shot = dict(camera=row["camera"], duration_s=ds[-1]["time_s"], detections=ds)
                    print(json.dumps(dict(id=f"{kind}/{key}", input=shot)), file=output)
                print(json.dumps(dict(id=key, xy=landing, eligible=eligible)), file=labels)
    if calls:
        raise ValueError("Predictions contain unknown clips")


def summary(values):
    ordered = sorted(values)
    if not ordered:
        return dict(count=0)
    return dict(count=len(ordered), median_m=median(ordered),
                p90_m=ordered[math.ceil(0.9 * len(ordered)) - 1],
                within_1m=sum(d <= 1 for d in ordered))


def report(directory):
    labels = index(read_rows(directory / "landings.jsonl"))
    predicted = index(read_rows(directory / "physics.jsonl"))
    oracle = index(read_rows(directory / "oracle-physics.jsonl"))
    errors = {"predicted": {}, "bounds": {}, "clean": {}}
    for key, row in labels.items():
        results = {"predicted": predicted[key]}
        for kind in row["eligible"]:
            results[kind] = oracle.pop(f"{kind}/{key}")
        for kind, result in results.items():
            if result["landing_m"] is not None:
                errors[kind][key] = math.dist(result["landing_m"][:2], row["xy"])
    if oracle:
        raise ValueError("Unexpected oracle results")
    common = set.intersection(*(set(v) for v in errors.values()))
    direct = errors["predicted"].keys() & errors["clean"].keys()
    return dict(matched_with_reference_landing=len(labels),
                predicted_vs_clean={k: summary(errors[k][i] for i in direct)
                                    for k in ("predicted", "clean")},
                available={k: summary(v.values()) for k, v in errors.items()},
                paired={k: summary(v[i] for i in common) for k, v in errors.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--prepare", type=Path, metavar="TEST_JSONL",
                        help="Export oracle inputs and separate landing labels before scoring")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.predictions)
    else:
        print(json.dumps(report(args.predictions), indent=2, allow_nan=False))
