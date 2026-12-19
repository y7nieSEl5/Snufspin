"""Paired candidate and contact scoring with unchanged phase and flight gates."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import reacquire_select
from court_contacts import models, proposals
from phase_model import features, phases
from reacquire_select import merge, select
from score import match_pairs
from sequence_eval import valid

from joint_direction import MODES, TRAIN, inputs, load
from joint_paths import read
from reacquire_net import additions, predict


def replay(key):
    pairs, pose = load(key)
    nets = models()
    prior = read(Path("data", key, "prior.json"))
    calls = {"prior": []}
    with np.load(Path("features", key + ".npz")) as f:
        for mode in MODES:
            tr, fr = pairs[mode]
            with_pose = mode in ("player", "motion")
            source = "motion" if with_pose else "ball"
            pretrained = Path(reacquire_select.__file__).with_name(
                "reacquire-" + source + ".npz"
            )
            phase = phases(nets[1], features(tr, fr, f[mode + "_hands"]))[:, 0]
            fixed = proposals(
                tr, fr, pose if with_pose else None, [(t, 1.0) for t in prior], nets
            )
            for enhanced in (False, True):
                checkpoint = Path("weights", mode + ".npz") if enhanced else pretrained
                prob = predict(inputs(f, mode, enhanced), checkpoint)
                name = mode + ("_dir" if enhanced else "")
                raw = additions(np.array(tr["frame_times_s"]), prior, prob)
                kept = select(tr, prior, fixed, prob, phase)
                calls[name] = [t for t in kept if t not in prior]
                calls[name + "_raw"] = [t for t in raw if t not in prior]

    for suffix in ("", "_dir", "_raw", "_dir_raw"):
        for group, first, second in (
            ("control", "motion", "both"),
            ("joint", "player", "physics"),
        ):
            calls[group + suffix] = merge(calls[first + suffix], calls[second + suffix])
    for name in ("graph", "physics", "joint", "control_dir", "graph_dir", "joint_dir"):
        calls["append_" + name] = merge(calls["control"], calls[name])
    return calls


def score(ref, prior, extra):
    if any(abs(t - u) < 0.45 for t in extra for u in prior):
        raise ValueError("New hit overlaps a prior call")
    pred = sorted(t for t in prior + extra if valid(ref, t))
    truth = ref["truth"]
    pairs = dict(match_pairs(truth, pred, 0.1))
    return dict(
        matches=len(pairs),
        extras=len(pred) - len(pairs),
        tight=len(match_pairs(truth, pred, 0.05)),
        missed=[t for j, t in enumerate(truth) if j not in pairs],
        unmatched=[t for j, t in enumerate(pred) if j not in pairs.values()],
    )


def summary(keys):
    control = read(Path(reacquire_select.__file__).with_name("reacquire-results.json"))["clips"]
    if len(keys) != len(set(keys)) or set(keys) != set(control):
        raise ValueError("Different replay set")
    hashes = {read(Path("data", k, "tr.json"))["video_sha256"] for k in keys}
    if len(hashes) != len(keys):
        raise ValueError("Repeated source video")
    clips = {}
    for key in keys:
        folder = Path("data", key)
        ref = read(folder / "ref.json")
        added = read(Path("results", key + ".json"))
        prior = read(folder / "prior.json")
        stats = {n: score(ref, prior, ts) for n, ts in added.items()}
        original = control[key]["combined"]
        baseline = stats["control"]
        if added["control"] != original["added_s"] or any(
            baseline[n] != original[m]
            for n, m in (("matches", "matches"), ("extras", "extras"), ("tight", "matched50"))
        ):
            raise ValueError((key, "Control mismatch", added["control"], original))
        for n, s in stats.items():
            s["gained"] = sorted(set(baseline["missed"]) - set(s["missed"]))
            s["lost"] = sorted(set(s["missed"]) - set(baseline["missed"]))
        clips[key] = stats
    return clips


def report(clips):
    with Path("joint-results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["variant", "group", "matches", "extras", "tight", "gained", "lost"])
        for mode in next(iter(clips.values())):
            for group in ("cub", "c", "c4", "bu", "train"):
                rows = [
                    r[mode]
                    for k, r in clips.items()
                    if (
                        k in TRAIN
                        if group == "train"
                        else k == group
                        if group == "c4"
                        else k[0] in group
                    )
                ]
                writer.writerow(
                    [
                        mode,
                        group,
                        *[sum(r[n] for r in rows) for n in ("matches", "extras", "tight")],
                        *[sum(len(r[n]) for r in rows) for n in ("gained", "lost")],
                    ]
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", nargs="?")
    args = p.parse_args()
    if args.key:
        result = replay(args.key)
        Path("results", args.key + ".json").write_text(json.dumps(result, allow_nan=False))
    else:
        clips = summary(Path("keys").read_text().split())
        Path("summary.json").write_text(json.dumps(clips, allow_nan=False))
        report(clips)
