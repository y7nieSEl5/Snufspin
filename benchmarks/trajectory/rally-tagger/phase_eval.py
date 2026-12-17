"""Compare event and shot-boundary scores using identical marks and clocks."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from phase_model import combine, decode
from phase_replay import GROUPS
from score import index, match_pairs, read_rows
from sequence_eval import valid
from shot_flights import windows
from timing_replay import score, totals


def variants(d):
    def view(name):
        m, x, z, c = [d[name + "_" + v] for v in ("motion", "features", "phase", "calls")]
        return m, x, z, list(map(tuple, c.tolist()))

    clock, times = d["clock"], d["times"]
    base, gap, restart = map(view, ("base", "gap", "restart"))
    m, x, _z, c = base
    yield "timing", c
    yield "scan", decode(clock, c, times, m, x)
    yield "phase", combine(clock, times, base)
    yield "replace_gap", gap[3]
    yield "replace_restart", restart[3]
    yield "anchored", combine(clock, times, base, gap)
    yield "full", combine(clock, times, base, gap, restart)
    for cutoff in (0.70, 0.75, 0.80):
        yield f"full_{cutoff:.2f}", combine(clock, times, base, gap, restart, cutoff)


def sufficiently_tracked(track, truth):
    ts = np.array([v["time_s"] for v in track["samples"]])
    return {i for i, t in enumerate(truth) if (abs(ts - t) <= 0.1).sum() >= 2}


def compare(dest, verify_cli=False, review=None):
    groups = {}
    pixels = json.loads((dest / "recovery.json").read_text())
    tracks = index(read_rows(dest / "paired.jsonl"))
    restarts = index(read_rows(dest / "restart.jsonl"))
    for group, keys in GROUPS.items():
        clips = groups.setdefault("september" if group == "september" else "development", {})
        for k in keys:
            ref = json.loads((dest / f"{k}-marks.json").read_text())
            h = ref["truth"]

            tr = tracks["old-" + k]
            sparse = set(range(len(h))) - sufficiently_tracked(tr, h)
            if len(sparse) != pixels[k]["sparse"]:
                raise ValueError("Mismatched recovery inputs")
            pixels[k]["with_restart_to_two"] = len(sparse & sufficiently_tracked(restarts[k], h))
            source = None
            if group == "september" and review:
                (source,) = read_rows(review / f"tracks/{k}/gap-only.jsonl")
            clips[k] = {}
            with np.load(dest / f"{k}-views.npz") as f:
                views = dict(f)
            for name, calls in variants(views):
                if verify_cli and group == "september" and name in ("phase", "full"):
                    (output,) = read_rows(dest / f"{k}-{name}.jsonl")
                    values = [(a["time_s"], a["score"]) for a in output["hits"]]
                    if output["video_sha256"] != tr["video_sha256"] or not np.allclose(
                        values, calls, atol=1e-6, rtol=0
                    ):
                        raise ValueError("CLI differs")
                times = [t for t, _ in calls if valid(ref, t)]
                metrics = score(h, times, ref["live_s"])
                paired = dict(match_pairs(h, times, 0.1))
                extras = {t for j, t in enumerate(times) if j not in paired.values()}
                if name == "timing":
                    original = set(paired)
                    old_extras = extras
                metrics.update(
                    gained=len(set(paired) - original),
                    lost=len(original - set(paired)),
                    new_extras=len(extras - old_extras),
                    removed_extras=len(old_extras - extras),
                    sparse_matches=len(sparse & paired.keys()),
                )
                if source is not None:
                    payload = {
                        "id": k,
                        "video_sha256": tr["video_sha256"],
                        "hits": [{"time_s": t} for t in times],
                    }
                    usable = [w is not None for w in windows(source, payload)]
                    metrics["windows"] = sum(usable)
                    metrics["separated_with_window"] = sum(
                        usable[paired[i]]
                        for i, (a, b) in enumerate(itertools.pairwise(h))
                        if i in paired
                        and paired.get(i + 1) == paired[i] + 1
                        and any(s <= a <= b <= e for s, e in ref["live_s"])
                    )
                clips[k][name] = metrics
            print(k, clips[k]["full"])
    result = {group: totals(clips) for group, clips in groups.items()}
    for group, g in result.items():
        print(
            group,
            "matched, extras, 50 ms, separated, gained, lost, new extras, removed extras, sparse matches",
        )
        for mode, row in g["pooled"].items():
            print(
                mode,
                *(
                    row[c]
                    for c in (
                        "matched",
                        "unmatched",
                        "matched_50ms",
                        "separated",
                        "gained",
                        "lost",
                        "new_extras",
                        "removed_extras",
                        "sparse_matches",
                    )
                ),
            )
    return dict(result, pixels=pixels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--verify-cli", action="store_true")
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    dest = args.dest
    result = compare(dest, args.verify_cli, args.review)
    (dest / "phase-results.json").write_text(json.dumps(result, indent=2) + "\n")
