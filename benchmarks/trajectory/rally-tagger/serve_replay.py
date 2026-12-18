"""Paired post-review diagnostic for the optional service correction."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from phase_replay import dataset
from refine_eval import decisions
from score import match_pairs, read_rows
from sequence_eval import valid
from serve_toss import correct
from unseen_review import prepare


def compare(tr, fr, calls, ref):
    corrected, changes = correct(tr, fr, calls)
    truth = ref["truth"]

    def score(items):
        times = [t for t, _ in items if valid(ref, t)]
        matches = dict(match_pairs(truth, times, 0.10))
        counts = {
            "matched": len(matches),
            "extras": len(times) - len(matches),
            "matched50": len(match_pairs(truth, times, 0.05)),
        }
        return counts, set(matches)

    old, base = score(calls)
    new, trial = score(corrected)
    return {
        "marks": len(truth),
        "sequence": old,
        "trial": new,
        "gained": len(trial - base),
        "lost": len(base - trial),
        "changes": changes,
    }


def replay(root, snapshot, september, cache):
    session, _, frozen = prepare(snapshot)
    reviewed = session.reviews(session.state)
    if not all(reviewed.values()):
        raise ValueError("Incomplete review")
    results = {}
    for k, r in reviewed.items():
        (track,) = read_rows(root / f"replay/{k}.jsonl")
        (signal,) = read_rows(root / f"replay/{k}-frame.jsonl")
        if track["video_sha256"] != frozen[k]["video_sha256"] or track["id"] != k:
            raise ValueError("Unmatched source")
        clock = session.clips[k]["times"]
        if track["frame_times_s"] != clock:
            raise ValueError("Wrong clock")
        approx = [
            clock[m["frame"]]
            for m in r["events"]
            if m["kind"] == "hit" and m.get("uncertain")
        ]
        ref = {"approx_s": approx, "unknown_s": []}
        ref["truth"] = [clock[i] for i in r["hit_frames"] if valid(ref, clock[i])]
        calls = [(p["time_s"], p["score"]) for p in frozen[k]["sequence"]]
        results[k] = compare(track, signal, calls, ref)
    for k, r in dataset(september)[1].items():
        with np.load(cache / f"{k}-views.npz") as f:
            calls = dict(decisions(dict(f)))["sequence"]
        ref = json.loads((cache / f"{k}-marks.json").read_text())
        results[k] = compare(r["track"], r["frame"], calls, ref)
    return {
        "revision": session.state["revision"],
        "session_sha256": hashlib.sha256(session.path.read_bytes()).hexdigest(),
        "frozen_sha256": hashlib.sha256(
            (snapshot / "frozen.json").read_bytes()
        ).hexdigest(),
        "clips": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "snapshot", "september", "cache"):
        p.add_argument(name, type=Path)
    print(json.dumps(replay(**vars(p.parse_args())), indent=2))
