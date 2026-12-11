"""One-to-one event scoring for synthetic, complete, or sparsely marked clips."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median


def match_pairs(truth, predicted, tolerance):
    # For ordered events, maximizing cardinality then minimizing absolute error
    # has a noncrossing optimum. A call can match at most one reference hit.
    previous = [(0, 0.0, (), ())] * (len(predicted) + 1)
    ordered = sorted((t, i) for i, t in enumerate(predicted))
    for t, ti in sorted((t, i) for i, t in enumerate(truth)):
        row = [(0, 0.0, (), ())]
        for j, (p, pi) in enumerate(ordered, 1):
            best = max(previous[j], row[-1])
            error = abs(t - p)
            if error <= tolerance:
                n, cost, errors, pairs = previous[j - 1]
                best = max(best, (n + 1, cost - error, errors + (error,), pairs + ((ti, pi),)))
            row.append(best)
        previous = row
    return previous[-1][3]


def match(truth, predicted, tolerance):
    return [abs(truth[i] - predicted[j]) for i, j in match_pairs(truth, predicted, tolerance)]


def read_rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def index(rows):
    result = {}
    for row in rows:
        if row["id"] in result:
            raise ValueError(f"Duplicate id {row['id']}")
        result[row["id"]] = row
    return result


def summarize(clips, tolerance):
    errors = []
    total = predicted = 0
    for truth, calls, complete in clips:
        errors.extend(match(truth, calls, tolerance))
        total += len(truth)
        predicted += len(calls)
    result = dict(references=total, calls=predicted, matched=len(errors),
                  median_matched_error_ms=round(1000 * median(errors), 2) if errors else None)
    if all(c[2] for c in clips):
        result.update(precision=len(errors) / predicted if predicted else None,
                      recall=len(errors) / total if total else None)
    return result


def merge_ranges(ranges):
    """Union overlapping or touching half-open time intervals."""
    merged = []
    for a, b in sorted(ranges):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def play_agreement(reviews, predictions, shots):
    """Compare labeled states to time covered by exported shot windows."""
    per_clip = {}
    for key, ((start, stop), downtime) in reviews.items():
        windows = []
        for hit in predictions[key]["hits"]:
            t = hit["time_s"]
            duration = shots[hit["id"]]["input"]["duration_s"]
            if not math.isfinite(duration) or duration <= 0 or not math.isfinite(t):
                raise ValueError(f"Invalid shot window for {key}")
            windows.append((t, t + duration))
        windows = merge_ranges(windows)
        # Intersect with each labeled stretch, including shots already in
        # progress at the start of the review. Gaps between shots stay empty.
        spans = []
        cursor = start
        for a, b in merge_ranges(downtime):
            if cursor < a:
                spans.append(("live", cursor, a))
            spans.append(("downtime", a, b))
            cursor = b
        if cursor < stop:
            spans.append(("live", cursor, stop))
        per_clip[key] = []
        for state, a, b in spans:
            covered = math.fsum(max(0., min(b, end) - max(a, begin)) for begin, end in windows)
            seconds = b - a
            agreed = covered if state == "live" else seconds - covered
            per_clip[key].append(dict(state=state, interval_s=[a, b], seconds=seconds,
                                      agreed_s=agreed, majority=agreed > seconds / 2 + 1e-9))

    result = dict(per_clip=per_clip)
    for state in ("live", "downtime"):
        spans = [s for clip in per_clip.values() for s in clip if s["state"] == state]
        seconds = sum(s["seconds"] for s in spans)
        agreed = sum(s["agreed_s"] for s in spans)
        result[state] = dict(intervals=len(spans), majority_intervals=sum(s["majority"] for s in spans),
                             seconds=seconds, agreed_s=agreed, fraction=agreed / seconds if seconds else None)
    return result


def score(reference, directory):
    predictions = index(read_rows(directory / "events.jsonl"))
    clips = {}
    selected_ids = []
    quiet = {}
    downtime = {}
    reviews = {}
    observed = 0
    dead_only = []
    synthetic = True
    for row in read_rows(reference):
        if "rally_id" in row:
            key = row["rally_id"]
            # Reference events remain authoritative even for wholly missed shots.
            truth = [e["time_s"] for e in row["events"] if e["kind"] == "hit"]
            if not row["events"]:
                dead_only.append(len(predictions[key]["hits"]))
            observed += sum(s["onset_offset_s"] is not None for s in row["samples"])
            complete = True
        else:
            synthetic = False
            key, truth, complete = row["id"], row["hits_s"], row["complete"]
            if type(complete) is not bool:
                raise ValueError("Declare whether all hits were annotated")
        hits = predictions[key]["hits"]
        if "interval_s" in row:
            start, stop = row["interval_s"]
            if not 0 <= start < stop or any(not start <= t < stop for t in truth):
                raise ValueError(f"Invalid scoring interval for {key}")
            ranges = row.get("quiet_s", [])
            if ranges:
                previous = -1
                for a, b in sorted([[start, stop], *ranges]):
                    if not previous <= a < b or a < 0 or not math.isfinite(b):
                        raise ValueError(f"Overlapping or invalid intervals for {key}")
                    previous = b
                quiet[key] = dict(seconds=sum(b - a for a, b in ranges),
                                  calls=sum(any(a <= h["time_s"] < b for a, b in ranges) for h in hits))
            hits = [h for h in hits if start <= h["time_s"] < stop]
        calls = [h["time_s"] for h in hits]
        if "downtime_s" in row:
            start, stop = row["interval_s"]
            previous = start
            ranges = row["downtime_s"]
            for a, b in ranges:
                if not previous <= a < b <= stop or any(a <= t < b for t in truth):
                    raise ValueError(f"Invalid downtime for {key}")
                previous = b
            if complete:
                reviews[key] = (row["interval_s"], ranges)
            # A call just before a serve may still match it. Only charge
            # unmatched calls as downtime errors, after full-clip matching.
            matched = {j for _, j in match_pairs(truth, calls, 0.1)}
            inside = {j for j, t in enumerate(calls) if any(a <= t < b for a, b in ranges)}
            downtime[key] = dict(seconds=sum(b - a for a, b in ranges), calls=len(inside),
                                 false_calls=len(inside - matched))
        selected_ids.extend(h["id"] for h in hits)
        if key in clips or any(not math.isfinite(t) or t < 0 for t in truth + calls):
            raise ValueError(f"Invalid timestamp or duplicate clip {key}")
        clips[key] = (truth, calls, complete)
    if not clips or clips.keys() != predictions.keys():
        raise ValueError("Provide one reference and prediction per clip, including empty clips")
    report = dict(clips=len(clips), complete=all(v[2] for v in clips.values()))
    for ms in (50, 100):
        report[f"within_{ms}ms"] = summarize(clips.values(), ms / 1000)
    if quiet:
        seconds = sum(s["seconds"] for s in quiet.values())
        count = sum(s["calls"] for s in quiet.values())
        report["quiet"] = dict(seconds=seconds, calls=count, calls_per_minute=count * 60 / seconds,
                               per_clip=quiet)
        for ms in (50, 100):
            active = report[f"within_{ms}ms"]
            calls = active["calls"] + count
            report[f"combined_{ms}ms"] = dict(calls=calls, matched=active["matched"],
                                             precision=active["matched"] / calls if calls else None,
                                             recall=active["recall"])
    if downtime:
        seconds = sum(d["seconds"] for d in downtime.values())
        errors = sum(d["false_calls"] for d in downtime.values())
        report["downtime_100ms"] = dict(seconds=seconds, false_calls=errors,
                                        false_calls_per_minute=60 * errors / seconds if seconds else None,
                                        per_clip=downtime)
    if synthetic:
        report["unobserved_hits"] = report["within_100ms"]["references"] - observed
        if dead_only:
            report["dead_only"] = dict(clips=len(dead_only), calls=sum(dead_only),
                                       clips_with_calls=sum(n > 0 for n in dead_only))
    else:
        report["per_clip_100ms"] = {k: summarize([v], 0.1) for k, v in clips.items()}
    ids = [hit["id"] for row in predictions.values() for hit in row["hits"]]
    shots_path = directory / "shots.jsonl"
    if reviews and shots_path.exists():
        shots = index(read_rows(shots_path))
        if len(ids) != len(shots) or set(ids) != shots.keys():
            raise ValueError("Every predicted hit needs exactly one shot window")
        report["shot_window_agreement"] = play_agreement(reviews, predictions, shots)
    physics = directory / "physics.jsonl"
    if physics.exists():
        methods = index(read_rows(physics))
        if len(ids) != len(methods) or set(ids) != methods.keys():
            raise ValueError("Every predicted shot needs exactly one physics result")
        report["physics_methods"] = Counter(methods[key]["method"] for key in selected_ids)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.reference, args.predictions), indent=2, allow_nan=False))
