"""Replay optional timing recovery on reviewed September hit marks and earlier date folds."""

import argparse
import gzip
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import torch

from contact_sequence import candidates, predict, select, support, swings
from contact_timing import CUTOFF, additions, clear, load_timing, proposals
from score import index, match_pairs, read_rows
from sequence_eval import train, valid
from train_contact_timing import EARLY, dense_reports, ensemble, examples


def score(truth, calls, live=None):
    pairs = dict(match_pairs(truth, calls, 0.1))
    stats = Counter(
        calls=len(calls),
        marks=len(truth),
        matched=len(pairs),
        unmatched=len(calls) - len(pairs),
        matched_50ms=len(match_pairs(truth, calls, 0.05)),
    )
    if live is not None:
        eligible = [
            i
            for i, (a, b) in enumerate(itertools.pairwise(truth))
            if any(s <= a <= b <= e for s, e in live)
        ]
        stats.update(
            intervals=len(eligible),
            separated=sum(i in pairs and pairs.get(i + 1) == pairs[i] + 1 for i in eligible),
        )
    return stats


def measure(ref, ratings, proposed):
    truth = ref["truth"]

    def times(items):
        return sorted(t for t, _ in items if valid(ref, t))

    base = times(select(ratings))
    rejected = times([(t, p) for t, p in ratings if p < 0.5])
    pairs = dict(match_pairs(truth, base, 0.1))
    remaining = [t for i, t in enumerate(truth) if i not in pairs]

    def run(extra):
        return score(truth, sorted(base + times(extra)), ref.get("live_s"))

    recovered = additions(proposed)
    new = times(recovered)
    # Count matches to still-unmatched marks with every old assignment fixed.
    extra_pairs = match_pairs(remaining, new, 0.1)
    result = {
        "baseline": run([]),
        "timing": run(recovered),
        "recovery": Counter(
            rejected=len(rejected),
            matchable=len(match_pairs(remaining, rejected, 0.1)),
            added=len(new),
            recovered=len(extra_pairs),
            new_unmatched=len(new) - len(extra_pairs),
        ),
    }
    if "live_s" in ref:
        # Control with the same number of additions per clip and identical spacing guards.
        allowed = [(t, p) for t, p in ratings if p < 0.5 and clear(base, t)]
        control = sorted(additions(allowed, 0), key=lambda r: -r[1])[: len(new)]
        result["same_count_context"] = run(control)
    for cutoff in (0.8, 0.9):
        result[f"timing_{cutoff}"] = run(additions(proposed, cutoff))
    return result


def totals(clips):
    combined = {}
    for rows in clips.values():
        for key, stats in rows.items():
            combined.setdefault(key, Counter()).update(stats)
    return {"pooled": combined, "clips": clips}


def september(root, replay, network):
    model = json.loads((root / "context/context-model.json").read_text())
    digest = hashlib.sha256((root / "frozen.json").read_bytes()).hexdigest()
    refs = index(read_rows(root / "assisted/marks.jsonl"))
    if set(refs) != {"t1", "t2", "t3"}:
        raise ValueError("Incomplete September review")
    clips = {}
    for k, ref in sorted(refs.items()):
        (track,) = read_rows(root / f"tracks/{k}/contact-input.jsonl")
        (signal,) = read_rows(root / f"tracks/{k}/pred/frames.jsonl")
        (pose,) = read_rows(root / f"tracks/{k}-players.jsonl")
        (dense,) = read_rows(root / f"attributes/dense/{k}-pose.jsonl")
        (original,) = read_rows(replay / f"{k}.jsonl")
        if (
            not ref["complete"]
            or ref["assisted"] != digest
            or ref["approx_s"]
            or ref["unknown_s"]
            or any(
                r["id"] != k or r["video_sha256"] != ref["video_sha256"]
                for r in (track, pose, original)
            )
        ):
            raise ValueError("Unexpected review or inputs")
        ratings = support(predict(candidates(track, signal), model), swings(pose, track))
        if [t for t, _ in select(ratings)] != [s["time_s"] for s in original["shots"]]:
            raise ValueError("Frozen contacts changed")
        proposed = proposals(ratings, track, dense, network)
        clips[k] = measure(dict(ref, truth=ref["hits_s"]), ratings, proposed)
    return totals(clips)


def development(root):
    with gzip.open(root / "dev-rev50-176.json.gz") as f:
        rows = json.load(f)
    poses = index(
        r for name in ("elevated", "tripod") for r in read_rows(root / f"tracks/{name}-zoom.jsonl")
    )
    dense = dense_reports(root, EARLY)
    for r in rows:
        r["items"] = candidates(r["track"], r["frame"])
    clips = {}
    for group in ("tripod", "validation"):
        test = [r for r in rows if r["suite"] == group]
        keys = [k for k in EARLY if k not in {r["key"] for r in test}]
        network = ensemble(examples(root, keys))
        model = train([r for r in rows if r["suite"] != group])
        for r in test:
            k = r["key"]
            track = dict(r["track"], id=k)
            ratings = support(predict(r["items"], model), swings(poses[k], track))
            clips[k] = measure(r, ratings, proposals(ratings, track, dense[k], network))
    return totals(clips)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("review", type=Path)
    p.add_argument("replay", type=Path)
    p.add_argument("--weights", type=Path, default=Path(__file__).with_name("timing-ensemble.npz"))
    p.add_argument("--development", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    result = {
        "cutoff": CUTOFF,
        "september": september(args.review, args.replay, load_timing(args.weights)),
    }
    if args.development:
        result["development"] = development(args.review)
    print(json.dumps(result, indent=2))
