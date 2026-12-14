"""Evaluate motion proposals with independent vetoes and original quiet guards."""

import argparse
import json
from pathlib import Path

from activity_decode import decode
from activity_eval import suites
from frame_score import peaks
from impact_apply import use_motion
from impact_peaks import DEST
from joint_eval import models_for
from joint_frames import predict
from quiet_intervals import load, quiet_core
from reproject import write
from retention import complement, evaluate
from score import index, merge_ranges, read_rows
from video_integrity import protect


def cautious(original, ranked, counts, times, mode):
    if any(original[k] != ranked[k] for k in ("id", "video_sha256", "duration_s")):
        raise ValueError("Different proposal sources")
    if use_motion(*counts):
        return original
    windows = [[t - 2.5, t + 2.5] for t in times]
    extra = protect(ranked, windows)["remove_s"]
    if mode == "guard":
        return protect(ranked, windows)
    if mode == "padded":
        extra = [[a + 1, b - 1] for a, b in extra if b - a >= 4.5]
    cuts = merge_ranges(original["remove_s"] + extra)
    return dict(original, remove_s=cuts, keep_s=list(complement(cuts, original["duration_s"])))


def plan(models, raw, other, ranked, first, second, original_frame, extra_frame, stalls):
    if any(raw[k] != ranked[k] for k in ("id", "video_sha256", "frame_times_s")):
        raise ValueError("Different track sources")
    for signal in (original_frame, extra_frame):
        if signal["id"] != raw["id"] or any(
            abs(a - b) > 1e-4
            for a, b in zip(signal["frame_times_s"], raw["frame_times_s"], strict=True)
        ):
            raise ValueError("Different event source or clock")
    quiet = dict(quiet_core(raw, other, first, second, stalls), stalled_s=stalls)
    results = {}
    for name, r in [("original", raw), ("rank", ranked)]:
        _, pred = predict(models, r)
        results[name] = decode(
            r, original_frame, {"id": raw["id"], "hits": first[0]}, pred, quiet, "guarded", other
        )
    times = [t for t, _ in peaks(extra_frame, 0, 0.55)]
    counts = (len(raw["samples"]), len(ranked["samples"]))
    for mode in ("guard", "extra", "padded"):
        results[mode] = cautious(results["original"], results["rank"], counts, times, mode)
    return results


def run():
    models = models_for("base", (801, 802))
    signals = index(read_rows(DEST / "fusion/pred/frames.jsonl"))
    report = {}
    for suite, base, labels, guard, keys in suites(Path("..")):
        raw, first = load(base)
        other, second = load(
            base.parent / (("link" if suite == "tripod" else "1-link") if guard else "linked")
        )
        guards = index(read_rows(guard)) if guard else {}
        frozen = index(
            read_rows(
                (base / "combined" if guard else Path("../feedback")) / "v5b-real/B/frames.jsonl"
            )
        )
        plans = {}
        for k in keys:
            if raw[k]["video_sha256"] != labels[k]["video_sha256"] or (
                guard and guards[k]["video_sha256"] != raw[k]["video_sha256"]
            ):
                raise ValueError("Wrong review")
            stalls = guards[k]["stalled_s"] if guard else []
            row = next(
                r for r in read_rows(DEST / "rank" / (k + ".jsonl")) if r["id"] == k + "-rx50"
            )
            result = plan(
                models,
                raw[k],
                other[k],
                dict(row, id=k),
                first[k],
                second[k],
                frozen[k],
                dict(signals[k + "-rev50"], id=k),
                stalls,
            )
            for name, p in result.items():
                plans.setdefault(name, {})[k] = p
        report[suite] = {}
        for name, rows in plans.items():
            active = evaluate(rows, {k: labels[k] for k in keys})["active_clips"]
            report[suite][name] = {
                k: active[k]
                for k in (
                    "dead_s",
                    "removed_dead_s",
                    "live_s",
                    "removed_live_s",
                    "removed_hits",
                    "dead_removed",
                    "endpoints",
                    "retained_endpoints",
                    "removed_unknown_s",
                )
            }
            print(suite, name, round(active["dead_removed"], 3), round(active["removed_live_s"], 3))
    (DEST / "guard.json").write_text(json.dumps(report, indent=2))


def export(args):
    models = models_for("base", (801, 802))
    raw, first = load(args.reference)
    other, second = load(args.linked)
    guards = index(read_rows(args.integrity))
    frozen = index(read_rows(args.reference / "combined/v5b-real/B/frames.jsonl"))
    (ranked,) = read_rows(args.ranked)
    (frame,) = read_rows(args.frames)
    k = ranked["id"]
    if guards[k]["video_sha256"] != raw[k]["video_sha256"]:
        raise ValueError("Missing stall mask")
    results = plan(
        models,
        raw[k],
        other[k],
        ranked,
        first[k],
        second[k],
        frozen[k],
        frame,
        guards[k]["stalled_s"],
    )
    write(args.output, [results["padded"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("audit")
    apply = sub.add_parser("export")
    for name in ("reference", "linked", "integrity", "ranked", "frames", "output"):
        apply.add_argument(name, type=Path)
    a = p.parse_args()
    if a.action == "export":
        export(a)
    else:
        run()
