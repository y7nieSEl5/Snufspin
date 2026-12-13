"""Tune frame-event thresholds on validation and score fixed held-out clips."""

import argparse
import bisect
import json
from collections import Counter
from pathlib import Path

from frame_data import KINDS, write_rows
from score import index, match_pairs, read_rows, summarize

NMS_SECONDS = (0.18, 0.09, 0.16)
FIELDS = ("hits", "bounces", "nets")


def clip_id(row):
    return row["rally_id"] if "rally_id" in row else row["id"]


def reviewed(row, kind, time):
    coverage = row.get("coverage_s")
    return ((coverage is None or any(a - 1e-6 <= time <= b + 1e-6
                                    for a, b in coverage.get(kind, [])))
            and not any(e["kind"] == kind and e.get("uncertain_s") is not None
                        and abs(time - e["time_s"]) <= e["uncertain_s"]
                        for e in row["events"]))


def reference(row, kind):
    return sorted(e["time_s"] for e in row["events"]
                  if e["kind"] == kind and e.get("uncertain_s") is None
                  and reviewed(row, kind, e["time_s"]))


def reviewed_interval(row, a, b):
    # An omitted approximate hit must not merge two flights into a reference shot.
    return (not any(start < b and end > a for start, end in row.get("downtime_s", []))
            and not any((e["kind"] == "net" and a <= e["time_s"] < b)
                        or (e["kind"] == "hit" and a < e["time_s"] < b)
                        for e in row["events"])
            and ("coverage_s" not in row or any(lo <= a and b <= hi
                                               for lo, hi in row["coverage_s"].get("hit", []))))


def peaks(row, k, threshold):
    # Mirrors the local-maximum suppression in the Rust default decoder.
    times = row["frame_times_s"]
    prob = [x[k] for x in row["probabilities"]]
    indices = sorted((i for i, p in enumerate(prob) if p >= threshold
                      and (i == 0 or p > prob[i - 1])
                      and (i + 1 == len(prob) or p >= prob[i + 1])),
                     key=lambda i: (-prob[i], i))
    accepted = []
    for i in indices:
        t = times[i]
        j = bisect.bisect_left(accepted, (t,))
        if all(abs(t - a) >= NMS_SECONDS[k] - 1e-6 for a, _ in accepted[max(0, j - 1):j + 1]):
            accepted.insert(j, (t, prob[i]))
    return accepted


def tune(reference_path, frames):
    rows = list(read_rows(reference_path))
    signals = index(read_rows(frames))
    chosen = []
    thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    for k, kind in enumerate(KINDS):
        targets = [reference(row, kind) for row in rows]
        if not any(targets):
            chosen.append(dict(kind=kind, threshold=None, validation_f1=None))
            continue

        def evaluate(threshold):
            matched = count = 0
            for row, labels in zip(rows, targets):
                calls = [t for t, _ in peaks(signals[clip_id(row)], k, threshold) if reviewed(row, kind, t)]
                matched += len(match_pairs(labels, calls, 0.100))
                count += len(calls)
            return 2 * matched / (sum(map(len, targets)) + count), threshold

        f1, threshold = max(map(evaluate, thresholds))
        chosen.append(dict(kind=kind, threshold=threshold, validation_f1=f1))
    return chosen


def score(reference_path, result, physics_path):
    calls = index(read_rows(result / "events.jsonl"))
    shots = index(read_rows(result / "shots.jsonl"))
    physics = index(read_rows(physics_path)) if physics_path else {}
    if physics_path and shots.keys() != physics.keys():
        raise ValueError("Stage2 outputs do not match the exported shot IDs")
    rows = {clip_id(row): row for row in read_rows(reference_path)}
    if rows.keys() != calls.keys():
        raise ValueError("Predicted and labeled clip IDs differ")
    counts = {kind: [] for kind in KINDS}
    per_clip = {}
    for key, row in rows.items():
        events = calls[key]
        hits = sorted(events["hits"], key=lambda c: c["time_s"])
        details = {}
        support = [h for h in hits if h["id"] in shots]
        # For the v3/v4 controls, count only Stage2-detected bounces. Refined or
        # detected local times map to the corresponding absolute clip clock.
        if "bounces" not in events and physics_path:
            events["bounces"] = []
            for h in support:
                pred = physics[h["id"]]
                bounce = pred["refined_bounce_s"]
                if bounce is None and pred["detected_bounce"] is not None:
                    bounce = pred["detected_bounce"]["time_s"]
                if bounce is not None:
                    events["bounces"].append(dict(time_s=h["time_s"] + bounce))
        for kind, field in zip(KINDS, FIELDS):
            if field not in events:
                continue
            truth = reference(row, kind)
            times = [c["time_s"] for c in events[field] if reviewed(row, kind, c["time_s"])]
            if "coverage_s" in row and not row["coverage_s"].get(kind):
                continue
            counts[kind].append((truth, times, True))
            details[kind] = {"50ms": summarize([(truth, times, True)], 0.050),
                             "100ms": summarize([(truth, times, True)], 0.100)}
        truth = reference(row, "hit")
        accepted = [h for h in hits if reviewed(row, "hit", h["time_s"])]
        times = [h["time_s"] for h in accepted]
        pairs = dict(match_pairs(truth, times, 0.100))
        eligible = interval_matches = 0
        for i, (a, b) in enumerate(zip(truth, truth[1:])):
            if not reviewed_interval(row, a, b):
                continue
            eligible += 1
            j, k = pairs.get(i), pairs.get(i + 1)
            interval_matches += (j is not None and k == j + 1
                                 and accepted[j]["id"] in shots)
        details["shot_intervals"] = dict(eligible=eligible, separated=interval_matches)
        details["downtime_hit_calls"] = sum(any(a <= t < b for a, b in row.get("downtime_s", [])) for t in times)
        # Real references are on the exact video clock. Synthetic exposures
        # use the simulator's nominal rate and per-point phase.
        radius = 1e-5 if "frame_times_s" in row else 0.49 / row["fps"]
        details["matched_hits_without_observation"] = sum(
            not any(abs(s["time_s"] - truth[i]) <= radius for s in row["samples"]) for i in pairs)
        if physics_path:
            methods = Counter(physics[h["id"]]["method"] for h in support)
            matched_methods = Counter(physics.get(accepted[j]["id"], {}).get("method", "no_shot")
                                      for j in pairs.values())
            details["reconstruction"] = dict(methods=dict(methods), matched_methods=dict(matched_methods),
                                             hits_without_shot=len(hits) - len(support))
        per_clip[str(key)] = details
    aggregate = {kind: {"50ms": summarize(v, 0.050), "100ms": summarize(v, 0.100)}
                 for kind, v in counts.items() if v}
    aggregate["shot_intervals"] = {k: sum(d["shot_intervals"][k] for d in per_clip.values())
                                   for k in ("eligible", "separated")}
    for k in ("downtime_hit_calls", "matched_hits_without_observation"):
        aggregate[k] = sum(d[k] for d in per_clip.values())
    if physics_path:
        for k in ("methods", "matched_methods"):
            total = Counter()
            for d in per_clip.values():
                total.update(d["reconstruction"][k])
            aggregate[k] = dict(total)
        aggregate["hits_without_shot"] = sum(d["reconstruction"]["hits_without_shot"] for d in per_clip.values())
    return dict(aggregate=aggregate, per_clip=per_clip)


def mine(reference_path, frames, threshold, max_per_clip):
    signals = index(read_rows(frames))
    for row in read_rows(reference_path):
        clip = signals.pop(clip_id(row))
        truth = reference(row, "hit")
        hard = [(t, p) for t, p in peaks(clip, 0, threshold)
                if reviewed(row, "hit", t) and all(abs(t - mark) > 0.15 for mark in truth)]
        times = row["frame_times_s"]
        for number, (t, p) in enumerate(sorted(hard, key=lambda item: -item[1])[:max_per_clip]):
            lo = bisect.bisect_left(times, t - 3.)
            hi = bisect.bisect_right(times, t + 3.)
            origin, end = times[lo], times[hi - 1]
            local = times[lo:hi]
            known = [[max(t - 0.10, a, origin) - origin, min(t + 0.10, b, end) - origin]
                     for a, b in row["coverage_s"]["hit"] if max(t - 0.10, a, origin) <= min(t + 0.10, b, end)]
            yield dict(
                id=f"{row['id']}-hard-{number}", recording=row["recording"],
                video_sha256=row["video_sha256"], camera=row["camera"],
                frame_times_s=[x - origin for x in local], coverage_s=dict(hit=known),
                events=[dict(e, time_s=e["time_s"] - origin)
                        for e in row["events"] if origin <= e["time_s"] <= end],
                samples=[dict(s, time_s=s["time_s"] - origin)
                         for s in row["samples"] if origin <= s["time_s"] <= end],
                mining=dict(false_hit_time_s=t, probability=p, source_clip=row["id"]),
            )
    if signals:
        raise ValueError("Unexpected mining clip IDs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score_args = commands.add_parser("score")
    score_args.add_argument("reference", type=Path)
    score_args.add_argument("results", type=Path)
    score_args.add_argument("--physics", type=Path)
    tune_args = commands.add_parser("tune")
    tune_args.add_argument("reference", type=Path)
    tune_args.add_argument("frames", type=Path)
    mine_args = commands.add_parser("mine")
    mine_args.add_argument("reference", type=Path)
    mine_args.add_argument("frames", type=Path)
    mine_args.add_argument("output", type=Path)
    mine_args.add_argument("--threshold", type=float, required=True)
    mine_args.add_argument("--max-per-clip", type=int, default=8)
    args = parser.parse_args()
    if args.command == "score":
        print(json.dumps(score(args.reference, args.results, args.physics), indent=2, allow_nan=False))
    elif args.command == "tune":
        print(json.dumps(tune(args.reference, args.frames), indent=2, allow_nan=False))
    else:
        write_rows(args.output, mine(args.reference, args.frames, args.threshold, args.max_per_clip))
