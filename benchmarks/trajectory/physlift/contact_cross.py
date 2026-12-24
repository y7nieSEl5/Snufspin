"""Compare the same frozen decoders on four different measurement paths."""

import argparse
import json
from pathlib import Path

import numpy as np
from contact_sequence import candidates, predict, select

from benchmarks.trajectory.physlift.motion_events import (
    TRAIN,
    match_pairs,
    score,
    valid,
)
from benchmarks.trajectory.physlift.motion_inputs import rows, write

SOURCES = ("old", "base", "far", "restart")


def prepare(archive, live, path):
    old = {r["id"]: r for r in rows(archive / "tracks.jsonl")}
    with path.open("x") as out:
        for row in rows(live):
            key, source = row["id"].split("-")
            if source == "base":
                original = old[key + "_base"]
                assert original["camera"] == row["camera"]
                write(out, dict(row, id=key + "-old", samples=original["samples"]))
            write(out, row)


def summarize(truth, live, calls):
    # Leave the final calls untouched. Count additional distinct proposals outside
    # their normal exclusion windows. The study does not tune any cutoff.
    pooled = {
        k: live[k] + [t for t in calls[k] if all(abs(t - u) >= 0.45 for u in live[k])]
        for k in truth
    }
    return dict(alone=score(truth, calls)[0], pooled=score(truth, pooled)[0])


def analyze(archive, path, trace):
    meta = json.loads(Path("motion-audit-8546458/meta.json").read_text())
    refs = {k: r for k, r in meta["refs"].items() if k not in TRAIN}
    truth = {k: r["truth"] for k, r in refs.items()}
    live = {
        k: [t for t in meta["calls"][k]["live"] if valid(t, r)] for k, r in refs.items()
    }
    context = json.loads(Path("rally-independent-04/context-model.json").read_text())
    tracks = {r["id"]: r for r in rows(path)}
    control = {r["id"]: r["hits"] for r in rows(archive / "v3/events.jsonl")}
    v3 = {r["id"]: r["hits"] for r in rows(Path("v3/events.jsonl"))}
    v5 = {r["id"]: r for r in rows(Path("v5/frames.jsonl"))}
    results = {}
    for source in SOURCES:
        times, ball, ratings = {}, {}, {}
        for k, ref in refs.items():
            name = k + "-" + source
            if source == "old":
                assert [(h["time_s"], h["direction"]) for h in v3[name]] == [
                    (h["time_s"], h["direction"]) for h in control[k + "_base"]
                ]
            times[k] = [h["time_s"] for h in v3[name] if valid(h["time_s"], ref)]
            ratings[k] = predict(candidates(tracks[name], v5[name]), context)
            ball[k] = [t for t, p in select(ratings[k]) if valid(t, ref)]
        entry = dict(
            v3=summarize(truth, live, times), v5_ball=summarize(truth, live, ball)
        )
        print(source, entry)
        results[source] = dict(entry, v3_times=times, ratings=ratings)
    records = json.loads(trace.read_text())
    for r in records:
        k, t = r["clip"], r["t"]
        r["cross"] = {}
        for source, entry in results.items():
            name = k + "-" + source
            v = v5[name]
            local = [
                p[0]
                for u, p in zip(v["frame_times_s"], v["probabilities"])
                if abs(u - t) <= 0.1
            ]
            ctx = [(u, p) for u, p in entry["ratings"][k] if abs(u - t) <= 0.1]
            r["cross"][source] = dict(
                v3_s=[u for u in entry["v3_times"][k] if abs(u - t) <= 0.25],
                matched=dict(match_pairs(truth[k], entry["v3_times"][k])).get(t),
                hit=max(local),
                context=ctx,
            )
            if source != "old":
                assert np.isclose(
                    max(local), r["views"][source]["max_hit"], atol=0.002
                ), name
        print(
            k,
            round(t, 3),
            *(
                f"{s} {round((x['matched'] - t) * 1e3) if x['matched'] is not None else '-'}"
                f"/{x['hit']:.2f}/{max([p for u, p in x['context']], default=0):.2f}"
                for s, x in r["cross"].items()
            ),
        )
    Path("cross-report.json").write_text(
        json.dumps(dict(records=records, results=results), indent=2, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", type=Path, metavar="LIVE_JSONL")
    group.add_argument("--analyze", type=Path, metavar="TRACE_JSON")
    args = parser.parse_args()
    path = Path("cross.jsonl")
    if args.prepare:
        prepare(args.archive, args.prepare, path)
    else:
        analyze(args.archive, path, args.analyze)
