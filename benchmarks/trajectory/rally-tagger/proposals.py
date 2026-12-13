"""Compare supported v5b bounce proposals on fixed v3 windows against Stage2."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from frame_score import reference, score
from score import index, match_pairs, read_rows


def candidates(events, shots, peaks):
    for key, row in events.items():
        for hit in row["hits"]:
            shot = shots[hit["id"]]
            duration = shot["input"]["duration_s"]
            for i, mark in enumerate(peaks[key]["bounces"]):
                t = mark["time_s"] - hit["time_s"]
                if 0.1 <= t <= duration - 0.055:
                    yield dict(shot, id=f"{hit['id']}/{i}", proposal_s=t,
                               parent=hit["id"], score=mark["score"])


def reprojection(fit, shot):
    camera = shot["input"]["camera"]
    pixels = {d["time_s"]: d["pixel"] for d in shot["input"]["detections"]}
    errors = []
    for s in fit["samples"]:
        relative = [a - b for a, b in zip(s["position_m"], camera["position_m"])]
        x, y, z = [sum(a * b for a, b in zip(axis, relative)) for axis in camera["world_to_camera"]]
        if z <= 0:
            return math.inf
        xy = [f * a / z + c for f, a, c in zip(camera["focal_px"], (x, y), camera["principal_px"])]
        t = min(pixels, key=lambda t: abs(t - s["time_s"]))
        if abs(t - s["time_s"]) > 1e-5:
            raise ValueError("Stage2 sample has no matching observation")
        errors.append(math.dist(xy, pixels[t]))
    return math.sqrt(sum(e**2 for e in errors) / len(errors)) if errors else math.inf


def compare(args, events, shots):
    baseline = index(read_rows(args.v3 / "physics.jsonl"))
    chosen = baseline.copy()
    fits = index(read_rows(Path("fits.jsonl")))
    best = {}
    for row in read_rows(Path("candidates.jsonl")):
        key = row["parent"]
        fit = fits.pop(row["id"])
        if fit["method"] != "two_arc_ode":
            continue
        delta = abs(fit["refined_bounce_s"] - row["proposal_s"])
        error = reprojection(fit, shots[key])
        if delta > 0.08 or error > 8:
            continue
        cost = error + 25 * delta - math.log(row["score"])
        if key not in best or cost < best[key][0]:
            best[key] = cost, fit
    if fits:
        raise ValueError("Unexpected proposal outputs")
    for key, (_, fit) in best.items():
        if baseline[key]["method"] != "two_arc_ode" or reprojection(fit, shots[key]) < reprojection(baseline[key], shots[key]):
            chosen[key] = dict(fit, id=key)
    with Path("selected.jsonl").open("x") as out:
        for fit in chosen.values():
            print(json.dumps(fit), file=out)
    paired = {}
    for label, predictions, path in [("automatic", baseline, args.v3 / "physics.jsonl"),
                                     ("assisted", chosen, Path("selected.jsonl"))]:
        result = score(args.reference, args.v3, path)["aggregate"]
        errors = []
        eligible = 0
        for row in read_rows(args.reference):
            hits = events[row["id"]]["hits"]
            truth = reference(row, "hit")
            pairs = dict(match_pairs(truth, [h["time_s"] for h in hits], 0.1))
            for i, (a, b) in enumerate(zip(truth, truth[1:])):
                if i not in pairs or pairs.get(i+1) != pairs[i]+1:
                    continue
                if any(x < b and y > a for x, y in row["downtime_s"]):
                    continue
                marks = [t for t in reference(row, "bounce") if a < t < b]
                if len(marks) != 1 or any(a <= t < b for t in reference(row, "net")):
                    continue
                eligible += 1
                h = hits[pairs[i]]
                fit = predictions[h["id"]]
                if fit["method"] == "two_arc_ode":
                    errors.append(abs(h["time_s"] + fit["refined_bounce_s"] - marks[0]))
        result.update(single_bounce_intervals=eligible, two_arc_intervals=len(errors),
                      accurate_two_arc=sum(e <= 0.1 for e in errors),
                      median_two_arc_timing_ms=1000 * median(errors) if errors else None)
        paired[label] = result
    changed = [k for k in chosen if chosen[k] is not baseline[k]]
    paired["changed"] = len(changed)
    paired["supported_windows"] = len(best)
    print(json.dumps(paired, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v3", type=Path)
    parser.add_argument("v5b", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("mode", choices=["prepare", "score"])
    args = parser.parse_args()
    events = index(read_rows(args.v3 / "events.jsonl"))
    shots = index(read_rows(args.v3 / "shots.jsonl"))
    if args.mode == "prepare":
        with Path("candidates.jsonl").open("x") as out:
            for row in candidates(events, shots, index(read_rows(args.v5b / "events.jsonl"))):
                print(json.dumps(row), file=out)
    else:
        compare(args, events, shots)
