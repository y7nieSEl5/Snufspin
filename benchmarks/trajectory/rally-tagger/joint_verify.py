"""Cross-fit a small verifier on earlier clips using the available pose features."""

import argparse
import json
from pathlib import Path

import numpy as np
from court_contacts import models
from phase_model import features, grid, phases
from reacquire_select import departure, merge
from sequence_eval import valid
from serve_arc import positions

from joint_direction import TRAIN, inputs, load
from joint_paths import read
from joint_replay import score
from reacquire_net import additions, predict

SOURCES = ("player", "physics", "graph")


def candidate_rows(key):
    pairs, _ = load(key)
    phase_model = models()[1]
    clock = np.array(pairs["base"][0]["frame_times_s"])
    times = grid(pairs["base"][0])
    prior = [] if key in TRAIN else read(Path("data", key, "prior.json"))
    suffix = "-except-" + key[0] if key in TRAIN else ""
    with np.load(Path("features", key + ".npz")) as f:
        data = dict(f)
    probs, phase, peaks, points = {}, {}, {}, {}
    for mode in SOURCES:
        tr, fr = pairs[mode]
        weight = Path("weights", mode + suffix + ".npz")
        probs[mode] = predict(inputs(data, mode), weight)
        phase[mode] = phases(phase_model, features(tr, fr, data[mode + "_hands"]))
        peaks[mode] = [t for t in additions(clock, prior, probs[mode]) if t not in prior]
        points[mode] = positions(tr)
    rows = []
    for mode in SOURCES:
        for t in peaks[mode]:
            window = abs(times - t) <= 0.10
            phase_ok = bool(phase[mode][window, 0].max() >= 0.8)
            flight = departure(points[mode], t)
            row = [float(probs[mode][window].max()), int(flight)]
            for n in SOURCES:
                z = phase[n][window]
                row += [
                    float(probs[n][window].max()),
                    float(z[:, 0].max()),
                    float(z[:, 1].max()),
                    float(data[n][window, 0].max()),
                ]
            m = data["player_hands"][window]
            row += [
                float(m[:, :, :2].min(2).max()),
                float(m[:, :, 3].max()),
                float(data["base"][window, 0].max()),
                float(data["base"][window, 1].max()),
            ]
            rows.append(dict(t=t, mode=mode, phase=phase_ok, flight=flight, x=row))
    return rows


def fit(rows):
    """Regularized logistic regression. Each training peak comes from another suite's fit."""
    x = np.asarray([r["x"] for r in rows])
    y = np.array([r["hit"] for r in rows], float)
    mean, std = x.mean(0), x.std(0).clip(min=0.05)
    mat = np.column_stack((np.ones(len(x)), (x - mean) / std))
    beta = np.zeros(mat.shape[1])
    reg = np.diag([0.0] + [5.0] * x.shape[1])
    for _ in range(25):
        prob = 1 / (1 + np.exp(-(mat @ beta)))
        grad = mat.T @ (prob - y) + reg @ beta
        hess = (mat.T * (prob * (1 - prob))) @ mat + reg
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.linalg.norm(step) < 1e-7:
            break
    return mean, std, beta


def promote(rows, original, params, cutoff):
    mean, std, beta = params

    def quality(r):
        z = beta[0] + ((np.array(r["x"]) - mean) / std) @ beta[1:]
        return 1 / (1 + np.exp(-z))

    ranked = sorted(rows, key=quality, reverse=True)
    return merge(original, [r["t"] for r in ranked if quality(r) >= cutoff])


def main():
    records = []
    for k in TRAIN:
        ref = read(Path("data", k, "ref.json"))
        for r in read(Path("verify", k + ".json")):
            if valid(ref, r["t"]):
                hit = min(abs(t - r["t"]) for t in ref["truth"]) <= 0.10
                records.append(dict(r, hit=hit))
    params = fit(records)
    print("Suite-held-out training peaks", len(records), sum(r["hit"] for r in records))
    clips = {}
    for k in Path("keys").read_text().split():
        if k in TRAIN:
            continue
        prior = read(Path("data", k, "prior.json"))
        ref = read(Path("data", k, "ref.json"))
        pred = read(Path("results", k + ".json"))
        rows = read(Path("verify", k + ".json"))
        for mode in SOURCES:
            assert sorted(r["t"] for r in rows if r["mode"] == mode) == pred[mode + "_dir_raw"]
        clips[k] = {}
        for cut in (0.95, 0.99):
            extra = promote(rows, prior + pred["control"], params, cut)
            new = [t for t in extra if t not in prior]
            clips[k][str(cut)] = dict(
                score(ref, prior, new), added=sorted(set(new) - set(pred["control"]))
            )
    Path("verified.json").write_text(json.dumps(clips, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", nargs="?")
    args = p.parse_args()
    if args.key:
        rows = candidate_rows(args.key)
        Path("verify", args.key + ".json").write_text(json.dumps(rows, allow_nan=False))
    else:
        main()
