"""Pair the frozen ball clock with player context and audit held-out calls."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from pilot import reviewed_labels
from score import index, match_pairs, read_rows, score


def equivalent_camera(a, b):
    if a.keys() != b.keys():
        return False
    for key, values in a.items():
        other = b[key]
        if key == "world_to_camera":
            values = [x for row in values for x in row]
            other = [x for row in other for x in row]
        if len(values) != len(other):
            return False
        if any(not math.isclose(x, y, rel_tol=0, abs_tol=1e-9)
               for x, y in zip(values, other)):
            return False
    return True


def paired_inputs(ball, review, context):
    references = json.loads(review.read_text())
    clips = index(read_rows(ball))
    if clips.keys() != references.keys():
        raise ValueError("The frozen ball tracks and review must cover the same clips")
    for key, row in clips.items():
        path = context / (key + ".json")
        ctx = json.loads(path.read_text())
        if (ctx["id"] != key or ctx["video_sha256"] != references[key]["video_sha256"]
                or not equivalent_camera(row["camera"], ctx["camera"])):
            raise ValueError(f"Expected aligned player context for {key}")
        for s, p in zip(row["samples"], ctx["samples"], strict=True):
            if (s["time_s"] != p["time_s"] or s["pixel"] != p["pixel"]
                    or p["players"].keys() != {"near", "far"}):
                raise ValueError(f"Camera or ball token mismatch for {key}")
            s["players"] = p["players"]
        # Preserve the v3 intrinsics, original ball clock and pixels exactly.
        yield row


def opening_indices(labels):
    live_starts = [labels["interval_s"][0], *(b for _, b in labels["downtime_s"])]
    live_stops = [*(a for a, _ in labels["downtime_s"]), labels["interval_s"][1]]
    hits = labels["hits_s"]
    for start, stop in zip(live_starts, live_stops, strict=True):
        i = next((i for i, t in enumerate(hits) if start <= t < stop), None)
        if i is not None:
            yield i


def diagnostics(labels, hits, calls, frames, net_times):
    matches = dict(match_pairs(hits, calls, .1))
    kept = set(matches.values())
    misses = [i for i in range(len(hits)) if i not in matches]
    errors = [j for j in range(len(calls)) if j not in kept]
    quiet = [j for j in errors if any(a <= calls[j] < b for a, b in labels["downtime_s"])]
    live = sorted(set(errors) - set(quiet))
    shifted = match_pairs([hits[i] for i in misses], [calls[j] for j in errors], .3)
    openers = list(opening_indices(labels))
    long_pause = max(labels["downtime_s"], key=lambda span: span[1] - span[0])
    return dict(
        matched_frames=[frames[i] for i in matches],
        missed_frames=[frames[i] for i in misses],
        first_hit_frames=[frames[i] for i in openers],
        first_hit_matches=[frames[i] for i in openers if i in matches],
        downtime_false_calls_s=[calls[j] for j in quiet],
        longest_pause_s=long_pause,
        longest_pause_false_calls=sum(long_pause[0] <= calls[j] < long_pause[1] for j in quiet),
        live_false_calls_near_net_300ms=sum(
            any(abs(calls[j] - t) <= .3 for t in net_times) for j in live),
        net_marks_with_live_false_call_300ms=sum(
            any(abs(calls[j] - t) <= .3 for j in live) for t in net_times),
        near_misses_300ms=[dict(frame=frames[misses[i]], call_s=calls[errors[j]],
                                 error_ms=round(1000 * (calls[errors[j]] - hits[misses[i]]), 2))
                            for i, j in shifted],
    )


def evaluate(pilot, review, marks, predictions):
    reviews = json.loads(review.read_text())
    rows = index(read_rows(marks))
    native = index(read_rows(predictions / "events.jsonl"))
    if not (rows.keys() == reviews.keys() == native.keys()):
        raise ValueError("Expected identical clip IDs in references and predictions")

    details = {}
    for key, labels in rows.items():
        track = json.loads((pilot / key / "track.json").read_text())
        mark = reviews[key]
        times = track["timestamps_s"]
        calibrated = reviewed_labels(key, mark, times)
        # A six-decimal frozen PTS file and the frame clock can differ by
        # floating-point roundoff when extrapolating the final frame end.
        if (track["video_sha256"] != mark["video_sha256"]
                or calibrated["hits_s"] != labels["hits_s"]
                or calibrated["downtime_s"] != labels["downtime_s"]
                or not math.isclose(calibrated["interval_s"][1], labels["interval_s"][1],
                                    rel_tol=0, abs_tol=1e-6)):
            raise ValueError(f"Review clock mismatch for {key}")
        net_times = [times[e["frame"]] for e in mark["events"] if e["kind"] == "net"]
        start, stop = labels["interval_s"]
        calls = [h["time_s"] for h in native[key]["hits"] if start <= h["time_s"] < stop]
        details[key] = diagnostics(labels, labels["hits_s"], calls, mark["hit_frames"], net_times)
    return dict(
        marks_sha256=hashlib.sha256(marks.read_bytes()).hexdigest(),
        metrics=score(marks, predictions),
        diagnostics=details,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pair = commands.add_parser("pair")
    for name in ("ball", "review", "context"):
        pair.add_argument(name, type=Path)
    audit = commands.add_parser("audit")
    for name in ("pilot", "review", "marks", "predictions"):
        audit.add_argument(name, type=Path)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "pair":
        for item in paired_inputs(**args):
            print(json.dumps(item, allow_nan=False, separators=(",", ":")))
    else:
        print(json.dumps(evaluate(**args), allow_nan=False, indent=2))
