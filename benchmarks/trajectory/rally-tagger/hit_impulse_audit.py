"""Diagnose the frozen WASB replay. Run inside the joint trials output directory."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

import reacquire_select as selection
from court_contacts import models, proposals
from frame_score import peaks
from joint_direction import TRAIN, inputs, load
from joint_paths import read
from phase_model import features, grid, phases
from reacquire_net import additions, predict
from score import match_pairs
from sequence_eval import valid
from serve_arc import positions


def flight(points, t, span=0.16):
    """Local image velocities on opposite sides of a known time, in px/s."""
    dt = points[:, 0] - t
    lines = []
    errors = []
    for sign in (-1, 1):
        mask = (sign * dt >= 0.02) & (sign * dt <= span)
        u = dt[mask]
        if len(u) < 3 or np.ptp(u) < 0.06:
            return dict(fit="sparse")
        xy = points[mask, 1:]
        design = np.column_stack([np.ones(len(u)), u])
        line = np.linalg.lstsq(design, xy, rcond=None)[0]
        errors.append(np.sqrt(np.mean(np.sum((design @ line - xy) ** 2, axis=1))))
        lines.append(line)
    gap, delta = np.linalg.norm(lines[1] - lines[0], axis=1)
    v, w = [line[1] for line in lines]
    a, b = np.linalg.norm([v, w], axis=1)
    return dict(fit="clean" if max(errors) <= 6 and gap <= 15 else "unstable",
                rms=max(errors), gap=gap, dv=delta, ds=abs(b - a),
                vx_in=v[0], vy_in=v[1], vx_out=w[0], vy_out=w[1])


def local(times, t, radius=0.1):
    return [u for u in times if abs(u - t) <= radius]


def trace(k, mode, pair, pose, nets, prior, cache, saved):
    tr, fr = pair
    motion = mode == "motion"
    weights = "reacquire-motion.npz" if motion else "reacquire-ball.npz"
    scores = predict(inputs(cache, mode, False), Path(selection.__file__).with_name(weights))
    z = phases(nets[1], features(tr, fr, cache[mode + "_hands"]))
    phase = z[:, 0]
    rows = proposals(tr, fr, pose if motion else None, [(t, 1.) for t in prior], nets)
    fixed = selection.select(tr, prior, rows)
    calls = selection.select(tr, prior, rows, scores, phase)
    if sorted(prior + saved[mode]) != calls:
        raise ValueError((k, mode, "replay mismatch"))
    ts = grid(tr)
    points = positions(tr)
    learned = [u for u in additions(np.array(tr["frame_times_s"]), fixed, scores) if u not in fixed]

    def explain(t):
        near = local(learned, t)
        passes = [u for u in near if phase[abs(ts - u) <= 0.1].max(initial=0) >= 0.8]
        stage = "below"
        if local(calls, t):
            stage = "kept"
        elif passes:
            assert not any(selection.departure(points, u) for u in passes)
            stage = "flight"
        elif near:
            stage = "phase"
        elif scores[abs(ts - t) <= 0.1].max(initial=0) >= 0.65:
            stage = "suppressed"
        mask = abs(ts - t) <= 0.1
        return {
            mode: stage,
            mode + "_score": scores[mask].max(initial=0),
            mode + "_contact": phase[mask].max(initial=0),
            mode + "_bounce": z[mask, 1].max(initial=0),
        }

    return explain


def samples(tr):
    if tr["camera"]["image_size_px"] != [1920, 1088]:
        raise ValueError("Fit tolerances assume 1920 by 1088")
    return np.asarray([[s["time_s"], *s["pixel"]] for s in tr["samples"]]).reshape(-1, 3)


def event_views(k, pairs, path):
    """Use only original WASB outputs from the paired detector replay."""
    with (path / (k + ".frames")).open() as stream:
        views = {x["id"].split("-")[1]: x for x in map(json.loads, stream)
                 if x["id"].startswith("wasb-") and x["id"].endswith("-" + k)}
    if set(views) != {"base", "gap", "restart", "multi", "far", "ball", "motion"}:
        raise ValueError((k, "missing WASB view"))
    for name, mode in (("base", "base"), ("ball", "both"), ("motion", "motion")):
        for key in ("frame_times_s", "probabilities"):
            if views[name][key] != pairs[mode][1][key]:
                raise ValueError((k, mode, "event signal mismatch"))
    return {name: [u for u, _ in peaks(frame, 0, 0.55)] for name, frame in views.items()}


def events(k, nets, path):
    ref = read(Path("data", k, "ref.json"))
    truth = [t for t in ref["truth"] if valid(ref, t)]
    if k in ("p2", "p3"):
        points = samples(load(k)[0]["both"][0])
        for name, times in (("hit", truth), ("bounce", ref["bounces"])):
            for t in times:
                if valid(ref, t):
                    yield dict(clip=k, group=name, time=t, **flight(points, t))
        return
    pairs, pose = load(k)
    prior = read(Path("data", k, "prior.json"))
    saved = read(Path("results", k + ".json"))
    if selection.merge(saved["motion"], saved["both"]) != saved["control"]:
        raise ValueError((k, "merge mismatch"))
    calls = sorted(t for t in prior + saved["control"] if valid(ref, t))
    matches = match_pairs(truth, calls, 0.1)
    rows = [("match" if i in dict(matches) else "miss", t) for i, t in enumerate(truth)]
    rows += [("extra", u) for j, u in enumerate(calls) if j not in {b for a, b in matches}]
    with np.load("features/" + k + ".npz") as cache:
        explain = [trace(k, mode, pairs[mode], pose, nets, prior, cache, saved)
                   for mode in ("both", "motion")]
    points = samples(pairs["both"][0])
    base = samples(pairs["base"][0])
    raw = event_views(k, pairs, path)
    for name, t in sorted(rows, key=lambda item: item[1]):
        yield dict(clip=k, group=name, time=t, **flight(points, t),
                   primary=flight(base, t)["fit"], **explain[0](t), **explain[1](t),
                   peaks=" ".join(mode for mode, times in raw.items() if local(times, t)),
                   calls=" ".join(f"{u:.6f}" for u in local(calls, t, 0.45)))


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: hit_impulse_audit.py <detector replay paths directory>")
    path = Path(sys.argv[1])
    torch.set_num_threads(1)
    nets = models()
    keys = Path("keys").read_text().split()
    rows = [r for k in keys if k not in TRAIN or k in ("p2", "p3") for r in events(k, nets, path)]
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(sys.stdout, fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})


if __name__ == "__main__":
    main()
