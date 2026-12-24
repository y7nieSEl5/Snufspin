"""Report net detection and hit confusion at a fixed net cutoff, without tuning on test."""

import argparse
import json
import os
from itertools import islice
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import tracks
from activity_context import save
from activity_reserved import inputs
from compete import predict
from data import TAG, read, rows
from holdout_score import archive
from path_net import AnchoredPathNet


def evaluate(scorer, models, policy, cases):
    result = dict(net_events=0, net_calls=0, matched=0, spurious_hits_near_net=0)
    if models[0].net_head is None:
        result.update(net_calls=None, matched=None)
    for key, row in cases:
        frame = predict(models, key, timing=policy["timing"])
        exact = [e for e in row["events"] if e.get("uncertain_s") is None]
        uncertain = [
            e["time_s"]
            for e in row["events"]
            if e["kind"] == "net" and e.get("uncertain_s") is not None
        ]
        coverage = row.get("coverage_s", {"net": [[0, frame["frame_times_s"][-1] + 0.02]]})["net"]

        def valid(t, intervals=coverage, ignored=uncertain):
            return any(a <= t <= b for a, b in intervals) and all(
                abs(t - u) > 0.15 for u in ignored
            )

        truth = [e["time_s"] for e in exact if e["kind"] == "net" and valid(e["time_s"])]
        hits = [e["time_s"] for e in exact if e["kind"] == "hit"]
        hit_calls = [t for t, _ in scorer.peaks(frame, 0, policy["threshold"])]
        result["net_events"] += len(truth)
        if "net" in frame["classes"]:
            calls = [t for t, _ in scorer.peaks(frame, 2, 0.5) if valid(t)]
            result["net_calls"] += len(calls)
            result["matched"] += len(scorer.match_pairs(truth, calls, 0.1))
        if row.get("start", -1) >= 0:
            result["serves"] = result.get("serves", 0) + 1
            result["detected_serves"] = result.get("detected_serves", 0) + int(
                any(abs(t - hits[0]) <= 0.1 for t in hit_calls)
            )
            result["prep_calls"] = result.get("prep_calls", 0) + sum(
                row["start"] <= t < hits[0] - 0.1 for t in hit_calls
            )
            a, b = row["handoff"]
            if a >= 0:
                result["throws"] = result.get("throws", 0) + 1
                result["throw_calls"] = result.get("throw_calls", 0) + sum(
                    a <= t < b for t in hit_calls
                )
        result["spurious_hits_near_net"] += sum(
            any(abs(t - u) <= 0.1 for u in truth) and all(abs(t - h) > 0.1 for h in hits)
            for t in hit_calls
        )
    return result


def synthetic_case(pair):
    index, row = pair
    tracks.generate(pair)
    key = f"sim{index}"
    path = Path(f"paths-{key}.npz")
    Path(f"hy-{index}.npz").rename(path)
    with np.load(path) as data:
        n = len(data["y"])
        shift = int(data["lead_frames"]) / row["fps"]
        start = float(data["toss_start_s"])
        handoff = data["handoff_s"].tolist()
    save(path.stem, np.full(n, -1, "f"), np.full(n, np.nan, "f"))
    events = [dict(e, time_s=e["time_s"] + shift) for e in row["events"]]
    return key, dict(events=events, start=start, handoff=handoff)


def simulated_cases():
    # Generate held-out hosts with the same training-only clutter and neighbor pool.
    tracks.donors = list(tracks.downtime("train"))
    tracks.masses = np.array([p[2] for _, _, _, frames in tracks.donors for f in frames for p in f])
    tracks.neighbor_pool = [
        r
        for r in islice(rows(TAG / "auxrun/data/train.jsonl"), 3072)
        if any(e["kind"] == "hit" for e in r["events"])
    ]
    records = rows(TAG / "auxrun/data/test.jsonl")
    Path("simulation").mkdir(exist_ok=True)
    os.chdir("simulation")
    with Pool(6) as pool:
        return pool.map(synthetic_case, enumerate(records, 10000))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--models", nargs="+", default=["frozen-model"])
    args = parser.parse_args()
    folders = [Path(p).resolve() for p in args.models]
    if args.synthetic:
        cases = simulated_cases()
    else:
        cases = []
        for row in rows(TAG / "abcd/reviewed-final/test.jsonl"):
            inputs(row)
            cases.append((row["id"], row))
    scorer = archive()
    for frozen in folders:
        policy = read(frozen / "policy.json")
        models = [
            AnchoredPathNet.from_checkpoint(torch.load(frozen / f"multi-{s}.pt", weights_only=True))
            .cuda()
            .eval()
            for s in policy["seeds"]
        ]
        print(json.dumps(dict(model=frozen.name, **evaluate(scorer, models, policy, cases))))
