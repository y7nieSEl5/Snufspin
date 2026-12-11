"""Score the frozen E2E-Spot event export and post-filter v3 hit calls."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
from statistics import median

from collect import REVIEW, clock

MASK = "spot-008-recall-1.5s"
TOLERANCES_MS = (50, 100)


def inside(t, spans):
    return any(a <= t < b for a, b in spans)


def first_hits(frames, downtime, end):
    """Return the first marked hit in each annotated live span."""
    starts = [0, *(b + 1 for _, b in downtime)]
    stops = [*(a for a, _ in downtime), end]
    result = []
    for i, (start, stop) in enumerate(zip(starts, stops)):
        first = next((f for f in frames if start <= f < stop), None)
        if first is not None:
            result.append((i > 0, start, first))
    return result


def native_events(events, times):
    rows = []
    seen = set()
    for event in events:
        label, f, score = (event[k] for k in ("label", "frame", "score"))
        kind = label.removeprefix("near_court_").removeprefix("far_court_")
        if (label not in {f"{side}_court_{kind}" for side in ("near", "far")}
                or kind not in {"swing", "serve", "bounce"}
                or type(f) is not int or not 0 <= 2 * f < len(times) - 1
                or f in seen or not 0 <= score <= 1):
            raise ValueError(f"Invalid native event {event}")
        seen.add(f)
        rows.append(dict(event, kind=kind, source_frame=2 * f, time_s=times[2 * f]))
    return rows


def hit_matches(matcher, frames, times, calls, ms):
    pairs = matcher([times[f] for f in frames], [e["time_s"] for e in calls], ms / 1000)
    return {j: frames[i] for i, j in pairs}


def metrics(calls, references, errors):
    n = len(errors)
    return dict(calls=calls, references=references, matched=n, false_calls=calls - n,
                misses=references - n, precision=n / calls if calls else None,
                recall=n / references if references else None,
                f1=2 * n / (calls + references) if calls + references else None,
                median_abs_error_ms=round(median(errors), 3) if n else None)


def evaluate_clip(matcher, times, hit_frames, bounce_frames, dead_frames, mask, spot, v3):
    if any(not math.isfinite(e["time_s"]) or not 0 <= e["time_s"] < times[-1] for e in v3):
        raise ValueError("v3 call outside the reviewed clip")
    dead = [(times[a], times[b + 1]) for a, b in dead_frames]
    contacts = [e for e in spot if e["kind"] != "bounce"]
    bounces = [e for e in spot if e["kind"] == "bounce"]
    kept = [e for e in v3 if inside(e["time_s"], mask)]
    variants = {"spot_contacts": (contacts, hit_frames), "spot_bounces": (bounces, bounce_frames),
                "v3": (v3, hit_frames), "v3_gated": (kept, hit_frames)}
    results, statistics, matches100 = {}, {}, {}
    for name, (calls, refs) in variants.items():
        statistics[name] = {}
        for ms in TOLERANCES_MS:
            matches = hit_matches(matcher, refs, times, calls, ms)
            errors = [1000 * abs(calls[j]["time_s"] - times[f]) for j, f in matches.items()]
            statistics[name][ms] = (len(calls), len(refs), errors)
            if ms == 100:
                matches100[name] = matches
        results[name] = {f"within_{ms}ms": metrics(*statistics[name][ms])
                         for ms in TOLERANCES_MS}
        results[name]["downtime_false_calls_100ms"] = sum(
            j not in matches100[name] and inside(e["time_s"], dead)
            for j, e in enumerate(calls))

    for calls, matches in ((contacts, matches100["spot_contacts"]), (bounces, matches100["spot_bounces"])):
        for j, e in enumerate(calls):
            nearest = min(hit_frames, key=lambda f: abs(times[f] - e["time_s"]))
            e.update(matched_reference_frame_100ms=matches.get(j), nearest_hit_frame=nearest,
                     delta_from_nearest_hit_ms=round(1000 * (e["time_s"] - times[nearest]), 3))

    starts = []
    for after_pause, start, f in first_hits(hit_frames, dead_frames, len(times) - 1):
        starts.append(dict(frame=f, time_s=times[f], live_start_s=times[start], after_pause=after_pause,
                           inside_mask=inside(times[f], mask),
                           matched_100ms={k: f in matches100[k].values()
                                          for k in ("spot_contacts", "v3", "v3_gated")}))
    before, after = set(matches100["v3"].values()), set(matches100["v3_gated"].values())
    removed = [dict(id=e["id"], time_s=e["time_s"], in_reviewed_downtime=inside(e["time_s"], dead),
                    baseline_matched_hit_frame_100ms=matches100["v3"].get(j))
               for j, e in enumerate(v3) if not inside(e["time_s"], mask)]
    results.update(native_events=spot, first_hits=starts, removed_v3_calls=removed,
                   v3_lost_hit_frames=sorted(before - after), v3_gained_hit_frames=sorted(after - before))
    return results, statistics


def load_rows(rows, key):
    result = {}
    for row in rows:
        if row[key] in result:
            raise ValueError(f"Duplicate clip {row[key]}")
        result[row[key]] = row
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def benchmark(pilot, reference, native, intervals, events, reference_score):
    matcher = runpy.run_path(str(reference_score))["match_pairs"]
    review = json.loads(reference.read_text())
    clips = json.loads(REVIEW.read_text())
    predictions = load_rows(json.loads(native.read_text()), "video")
    v3 = load_rows((json.loads(line) for line in events.read_text().splitlines()), "id")
    coverage = json.loads(intervals.read_text())
    if not (clips.keys() == review.keys() == predictions.keys() == v3.keys() == coverage.keys()):
        raise ValueError("Expected exactly one row per frozen clip in every input")
    result, tallies = {}, {}
    for key, frozen in clips.items():
        marks, stored = review[key], coverage[key]
        if any(marks[k] != value for k, value in frozen.items()):
            raise ValueError(f"Review differs from vision benchmark for {key}")
        times = clock(pilot / key / "clean.mp4", frozen)
        dead = [(times[a], times[b + 1]) for a, b in frozen["downtime_frames"]]
        mask = stored["live_s"][MASK]
        if (not math.isclose(stored["duration_s"], times[-1], abs_tol=1e-6)
                or stored["downtime_s"] != [list(span) for span in dead]
                or any(not 0 <= a < b <= times[-1] for a, b in mask)
                or any(b >= c for (_, b), (c, _) in zip(mask, mask[1:]))):
            raise ValueError(f"Invalid mask or mismatched clock for {key}")
        hits = [e["frame"] for e in marks["events"] if e["kind"] == "hit"]
        bounces = [e["frame"] for e in marks["events"] if e["kind"] == "bounce"]
        if hits != marks["hit_frames"]:
            raise ValueError(f"Inconsistent hit labels for {key}")
        result[key], tallies[key] = evaluate_clip(
            matcher, times, hits, bounces, frozen["downtime_frames"], mask,
            native_events(predictions[key]["events"], times), v3[key]["hits"])

    overall = {}
    for k in next(iter(tallies.values())):
        overall[k] = {}
        for ms in TOLERANCES_MS:
            rows = [x[k][ms] for x in tallies.values()]
            overall[k][f"within_{ms}ms"] = metrics(sum(a for a, _, _ in rows),
                                                  sum(b for _, b, _ in rows),
                                                  [e for _, _, errors in rows for e in errors])
        overall[k]["downtime_false_calls_100ms"] = sum(
            row[k]["downtime_false_calls_100ms"] for row in result.values())
    return dict(mask=MASK, sha256=dict(reference=digest(reference), native=digest(native),
                                      intervals=digest(intervals), v3_events=digest(events),
                                      reference_score=digest(reference_score)),
                overall=overall, per_clip=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "reference", "native", "intervals", "events", "reference_score"):
        parser.add_argument(name, type=Path)
    print(json.dumps(benchmark(**vars(parser.parse_args())), indent=2, allow_nan=False))
