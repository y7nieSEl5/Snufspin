"""Compare the released spotters on the same frame clock and 63 labeled hits."""

import argparse
import gzip
import hashlib
import json
import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
import runpy

from collect import REVIEW
from score import score as score_intervals, union
from score_spot_events import MASK, TOLERANCES_MS, evaluate_clip, load_rows, metrics


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
        return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def load_clock(pilot, key, clip, baseline):
    track = read_json(pilot / key / "track.json")
    times = track["timestamps_s"]
    sha = clip["video_sha256"]
    if (track["video_sha256"] != sha or digest(pilot / key / "clean.mp4") != sha
            or clip["frames"] != [0, len(times) - 1] or times[0] != 0.
            or any(a >= b for a, b in zip(times, times[1:]))):
        raise ValueError(f"Review video or clock mismatch for {key}")
    times.append(round(2 * times[-1] - times[-2], 6))
    if (times[-1] != baseline["duration_s"]
            or [[times[a], times[b + 1]] for a, b in clip["downtime_frames"]]
            != baseline["downtime_s"]):
        raise ValueError(f"Clock differs from the frozen RGB benchmark for {key}")
    return times


def events_on_clock(events, times, step):
    rows = []
    for event in events:
        label, f, score = (event[k] for k in ("label", "frame", "score"))
        kind = label.removeprefix("near_court_").removeprefix("far_court_")
        if (kind not in {"bounce", "swing", "serve", "stroke", "return"}
                or type(f) is not int or not 0 <= f * step < len(times) - 1
                or not 0 <= score <= 1):
            raise ValueError(f"Invalid event {event}")
        rows.append(dict(event, kind=kind, source_frame=f * step, time_s=times[f * step]))
    return rows


def activity_rank(clocks, foreground, downtime):
    """Time-weighted live-versus-downtime AUROC with the same ±1.5 s window."""
    times, stride = clocks
    exposures = times[:-1:stride]
    counts = defaultdict(lambda: [0., 0.])
    for a, b in zip(times, times[1:]):
        center = (a + b) / 2
        left = bisect_left(exposures, center - 1.5)
        right = bisect_right(exposures, center + 1.5)
        peak = max(foreground[left:right], default=0.)
        dead = any(start <= center < stop for start, stop in downtime)
        counts[peak][int(dead)] += b - a
    return counts


def rank_auc(counts):
    correct = negatives = positives = 0.
    for live, dead in (counts[key] for key in sorted(counts)):
        correct += live * (negatives + .5 * dead)
        negatives += dead
        positives += live
    return correct / (positives * negatives) if positives and negatives else None


def pool(result, tallies):
    overall = {}
    for k in next(iter(tallies.values())):
        overall[k] = {}
        for ms in TOLERANCES_MS:
            stats = [row[k][ms] for row in tallies.values()]
            overall[k][f"within_{ms}ms"] = metrics(sum(a for a, _, _ in stats),
                                                   sum(b for _, b, _ in stats),
                                                   [x for _, _, err in stats for x in err])
        overall[k]["downtime_false_calls_100ms"] = sum(
            row[k]["downtime_false_calls_100ms"] for row in result.values())
    return overall


def run(pilot, reference, reference_score, v3_events, baseline_cache, runs):
    matcher = runpy.run_path(str(reference_score))["match_pairs"]
    frozen_clips = read_json(REVIEW)
    marks = read_json(reference)
    frozen_intervals = read_json(REVIEW.with_name("intervals.json"))
    v3 = load_rows((json.loads(line) for line in v3_events.read_text().splitlines()), "id")
    if not (frozen_clips.keys() == marks.keys() == frozen_intervals.keys() == v3.keys()):
        raise ValueError("Mismatched clip sets")
    for k, clip in frozen_clips.items():
        if any(marks[k][name] != value for name, value in clip.items()):
            raise ValueError(f"Review changed for {k}")
    clocks = {k: load_clock(pilot, k, clip, frozen_intervals[k]) for k, clip in frozen_clips.items()}
    data = {k: dict(duration_s=base["duration_s"], downtime_s=base["downtime_s"], live_s={})
            for k, base in frozen_intervals.items()}
    report = dict(review_sha256=digest(reference), v3_events_sha256=digest(v3_events), methods={})
    specs = [("spot-008", baseline_cache / "008.json", baseline_cache / "008.score.json.gz",
              dict(source_step=2), False)]
    for model in ("deed-big", "deed-small", "f3ed"):
        folder = runs / model
        meta = read_json(folder / "input.json")
        specs.append((model, folder / "native.json", folder / "scores.json.gz", meta, False))
        if model.startswith("deed"):
            for suffix in ("validation-nms", "test-nms"):
                specs.append((model + "-" + suffix, folder / (suffix + ".json"),
                              folder / "scores.json.gz", meta, True))

    for method, native, path, meta, nms in specs:
        pred = load_rows(read_json(native), "video")
        with gzip.open(path, "rt") as stream:
            scores = json.load(stream)
        if pred.keys() != frozen_clips.keys() or scores.keys() != frozen_clips.keys():
            raise ValueError(f"Clips missing from {method}")
        result, tallies = {}, {}
        ranks = defaultdict(lambda: [0., 0.])
        for k, clock in clocks.items():
            clip = marks[k]
            step = meta["source_step"]
            n = len(clock) - 1
            if n % step or len(scores[k]) != n // step:
                raise ValueError(f"Unexpected score count for {method} {k}")
            starts, foreground = [], []
            for i, row in enumerate(scores[k]):
                if (len(row) != (2 if method == "f3ed" else 7) or
                        any(not math.isfinite(p) or not 0 <= p <= 1 for p in row)):
                    raise ValueError(f"Invalid distribution for {method} {k} frame {i}")
                peak = max(row[1:])
                foreground.append(peak)
                if peak >= .01:
                    starts.append(clock[i * step])
            by_score = union([(t - 1.5, t + 1.5) for t in starts], clock[-1])
            if method == "spot-008" and by_score != frozen_intervals[k]["live_s"][MASK]:
                raise ValueError(f"E2E-Spot mask did not reproduce for {k}")
            rank = activity_rank((clock, step), foreground, data[k]["downtime_s"]) if not nms else None
            if not nms:
                data[k]["live_s"][method] = by_score
                for value, (live, dead) in rank.items():
                    ranks[value][0] += live
                    ranks[value][1] += dead
            bouts = events_on_clock(pred[k]["events"], clock, step)
            hits = clip["hit_frames"]
            bounces = [e["frame"] for e in clip["events"] if e["kind"] == "bounce"]
            result[k], tallies[k] = evaluate_clip(matcher, clock, hits, bounces, clip["downtime_frames"],
                                                  by_score, bouts, v3[k]["hits"])
            if not nms:
                result[k]["activity_auroc"] = rank_auc(rank)
                result[k]["peak_foreground_score"] = max(foreground)
                result[k]["samples_at_0.01_foreground"] = len(starts)
            if nms:
                # This is a separate discrete operating point for the same score trace.
                for field in ("v3", "v3_gated", "removed_v3_calls",
                              "v3_lost_hit_frames", "v3_gained_hit_frames"):
                    del result[k][field]
                for field in ("v3", "v3_gated"):
                    del tallies[k][field]
            if method == "f3ed":
                del result[k]["spot_bounces"]
                del tallies[k]["spot_bounces"]
        report["methods"][method] = dict(source=meta, native_sha256=digest(native),
                                          scores_sha256=digest(path), overall=pool(result, tallies),
                                          per_clip=result)
        if not nms:
            report["methods"][method]["activity_auroc"] = rank_auc(ranks)
    report["downtime_masks"] = list(score_intervals(data))
    report["mask_intervals"] = data
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "reference", "reference_score", "v3_events", "baseline_cache", "runs"):
        parser.add_argument(name, type=Path)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
