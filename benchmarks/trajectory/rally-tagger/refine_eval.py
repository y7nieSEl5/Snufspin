"""Paired contact replay on frozen views with optional phase refits."""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from contact_refine import refine
from phase_eval import variants
from phase_fit import attach, fit
from phase_model import phases
from phase_replay import GROUPS, dataset
from score import match_pairs, read_rows
from sequence_eval import valid
from shot_flights import windows
from timing_replay import score
from train_contact_timing import EARLY


def decisions(cache):
    views = [
        tuple(cache[f"{n}_{part}"] for part in ("motion", "features", "phase"))
        for n in ("base", "gap", "restart")
    ]
    baseline = dict(variants(cache))["full"]
    yield "full", baseline
    for mode, options in [
        ("timing", {"recover": False}),
        ("sequence", {}),
        ("cutoff_055", {"threshold": 0.55}),
        ("cutoff_060", {"threshold": 0.60}),
    ]:
        yield mode, refine(cache["clock"], cache["times"], baseline, views, **options)


def evaluate(cache, ref, track=None, cli=None):
    h = ref["truth"]
    metrics = {}
    for name, calls in decisions(cache):
        if cli is not None and name == "sequence":
            (result,) = read_rows(cli)
            pairs = [(a["time_s"], a["score"]) for a in result["hits"]]
            if (
                result["id"] != track["id"]
                or result["video_sha256"] != track["video_sha256"]
                or len(calls) != len(pairs)
                or not np.allclose(calls, pairs, atol=1e-6, rtol=0)
            ):
                raise ValueError("Inference and replay differ")
        times = [t for t, p in calls if valid(ref, t)]
        current = dict(match_pairs(h, times, 0.1))
        counts = score(h, times, ref["live_s"])
        if name == "full":
            old = set(current)
        else:
            counts.update(
                gained=len(current.keys() - old), lost=len(old - current.keys())
            )
        if track is not None:
            payload = {
                "id": track["id"],
                "video_sha256": track["video_sha256"],
                "hits": [{"time_s": t} for t in times],
            }
            usable = [shot is not None for shot in windows(track, payload)]
            counts.update(
                windows=sum(usable),
                separated_with_window=sum(
                    usable[current[i]]
                    for i, (a, b) in enumerate(itertools.pairwise(h))
                    if i in current
                    and current.get(i + 1) == current[i] + 1
                    and any(start <= a <= b <= end for start, end in ref["live_s"])
                ),
            )
        metrics[name] = counts
    return metrics


def replay(root, dest, verify=None, repeat=False):
    # Earlier clips train on the opposite suite. September uses all earlier clips.
    if repeat:
        _, rows = dataset(root)
        attach(rows, dest)
    previous = json.loads((dest / "phase-results.json").read_text())
    report = {"clips": {}, "pooled": {}, "refits": {}}
    for seed in (731, 732, 733) if repeat else (731,):
        pooled = {}
        for group, keys in GROUPS.items():
            section = "september" if group == "september" else "development"
            if repeat:
                net = fit(rows, [k for k in EARLY if k not in keys], seed)
            for k in keys:
                ref = json.loads((dest / f"{k}-marks.json").read_text())
                with np.load(dest / f"{k}-views.npz") as f:
                    cache = dict(f)
                if repeat:
                    for source in ("base", "gap", "restart"):
                        cache[source + "_phase"] = phases(
                            net, cache[source + "_features"]
                        )
                track = cli = None
                if group == "september":
                    (track,) = read_rows(root / f"tracks/{k}/gap-only.jsonl")
                    if verify and seed == 731:
                        cli = verify / f"{k}-sequence.jsonl"
                results = evaluate(cache, ref, track, cli)
                if seed == 731:
                    checked = previous[section]["clips"][k]["full"]
                    if any(
                        checked[key] != n
                        for key, n in results["full"].items()
                        if key in checked
                    ):
                        raise ValueError("Prior replay changed")
                    report["clips"][k] = {
                        key: results[key] for key in ("full", "sequence")
                    }
                for key, values in results.items():
                    pooled.setdefault(section, {}).setdefault(key, Counter()).update(
                        values
                    )
        if seed == 731:
            report["pooled"] = pooled
        else:
            report["refits"][seed] = {
                k: {name: s[name] for name in ("full", "sequence")}
                for k, s in pooled.items()
            }
        print(seed, pooled["september"]["sequence"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("review", "cache", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--verify", type=Path, help="Directory containing the September CLI predictions"
    )
    parser.add_argument(
        "--repeat", action="store_true", help="Refit the phase model with seeds 731-733"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = replay(args.review, args.cache, args.verify, args.repeat)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
