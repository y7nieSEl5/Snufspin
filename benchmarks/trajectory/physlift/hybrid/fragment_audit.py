"""Run after holdout_score.py bc and ud. Use the same two seeds and peak matcher."""

import csv
from pathlib import Path

import numpy as np
import torch

import compete
from holdout_score import (
    LIVE,
    SEEDS,
    archive,
    candidates,
    model_pair,
    read,
    split,
    tune,
)

TARGETS = {"bc": ("c1", "c2", "c3", "b8"), "ud": ("d2", "d4")}


def write(name, rows, prefix=""):
    with open(prefix + "fragment_" + name + ".csv", "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def calls(scorer, point, threshold):
    truth, peaks = point
    times = [t for t, p in peaks if p >= threshold]
    found = {i: times[j] for i, j in scorer.match_pairs(truth, times, 0.1)}
    return found, len(times) - len(found)


def near(peaks, t):
    return max(((p, u) for u, p in peaks if abs(u - t) <= 0.1 + 1e-9), default=(None, None))


def describe(t, trace, points, matches, i):
    grid = np.arange(len(trace["support"])) / 60
    window = abs(grid - t) <= 0.1 + 1e-9
    row = dict(ref_s=t, anchor_ticks=int(trace["support"][window].sum()))
    for name, (_, peaks) in points.items():
        p, u = near(peaks, t)
        row[name + "_peak_s"] = u
        row[name + "_peak"] = p
        row[name + "_raw_max"] = trace[name][window, 0].max()
        row[name + "_match_s"] = matches[name].get(i)
    for name in ("anchor", "fragments"):
        u = row[name + "_peak_s"]
        for channel in ("anchor", "fragments", "weight", "blend"):
            row[channel + "_at_" + name] = (
                trace[channel][round(u * 60), 0] if u is not None else None
            )
    return {
        k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v for k, v in row.items()
    }


def audit(group, keys, summary, events, predictions):
    scorer = archive()
    refs = read(LIVE / "meta.json")["refs"]
    labels = {k: dict(v, hits_s=v["truth"]) for k, v in refs.items()}
    _, dev, test = split(group, refs)
    assert set(keys) <= set(test)
    models = [model_pair(group, s)[1] for s in SEEDS]
    saved = {
        name: torch.load(Path(group) / (kind + "-frames.pt"), weights_only=True)
        for name, kind in [("anchor", "selected"), ("blend", "anchored")]
    }
    traces = {}
    points = {}
    for key in [*dev, *keys]:
        trace = traces[key] = {}
        frame = compete.predict(models, key, trace)
        trace["blend"] = np.asarray(frame["probabilities"])
        if key in keys:
            for name, frames in saved.items():
                np.testing.assert_allclose(
                    trace[name], frames[key]["probabilities"], atol=1e-4, rtol=0
                )
        for name in ("anchor", "fragments", "blend"):
            f = dict(frame, probabilities=trace[name].tolist())
            points.setdefault(name, {}).update(candidates(scorer, labels, {key: f}))
    thresholds = {name: tune(scorer, {k: p[k] for k in dev})[0] for name, p in points.items()}
    print(group, thresholds, flush=True)
    official = {
        (r["key"], r["mode"], r["model"]): r for r in read(Path(group) / "scores.json")
    }
    for key in keys:
        clip = {name: p[key] for name, p in points.items()}
        truth = clip["anchor"][0]
        for mode, cut in [
            ("calibrated", None),
            ("fixed", 0.55),
            ("blend_cut", thresholds["blend"]),
        ]:
            matches = {}
            for name, point in clip.items():
                th = cut if cut is not None else thresholds[name]
                found, extra = calls(scorer, point, th)
                if name != "fragments" and mode != "blend_cut":
                    kind = "selected" if name == "anchor" else "anchored"
                    r = official[key, mode, kind]
                    assert th == r["threshold"] and sorted(found) == r["found"]
                    assert len(found) + extra == r["calls"]
                matches[name] = found
                summary.append(
                    dict(
                        group=group,
                        key=key,
                        mode=mode,
                        model=name,
                        threshold=th,
                        hits=len(truth),
                        matches=len(found),
                        extra=extra,
                    )
                )
                if mode == "calibrated":
                    refs_by_time = {u: truth[i] for i, u in found.items()}
                    for u, p in point[1]:
                        if p >= th:
                            predictions.append(
                                dict(
                                    key=key,
                                    model=name,
                                    time_s=round(u, 6),
                                    score=round(p, 6),
                                    ref_s=refs_by_time.get(u),
                                )
                            )
            if mode == "calibrated":
                events.extend(
                    dict(key=key, **describe(t, traces[key], clip, matches, i))
                    for i, t in enumerate(truth)
                )


if __name__ == "__main__":
    summary, events, predictions = [], [], []
    for group, keys in TARGETS.items():
        audit(group, keys, summary, events, predictions)
    write("clips", summary, "availability_")
    write("events", events, "availability_")
    write("calls", predictions, "availability_")
