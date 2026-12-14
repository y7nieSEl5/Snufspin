"""Measure two-sided image evidence at contact. No new labels or pose dependencies."""

import json
from collections import Counter

import numpy as np

from adapt_score import found, groups, valid
from frame_score import peaks
from motion_support import anchors
from score import index, read_rows
from stereo_audit import path_for
from stereo_score import summarize
from wasb_adapt import AUDIT, OUT, load


def segment(dt, xy):
    if len(dt) < 3 or min(abs(dt)) > 0.085 or np.ptp(dt) < 0.03:
        return
    design = np.column_stack((np.ones_like(dt), dt))
    fit = np.linalg.lstsq(design, xy, rcond=None)[0]
    rms = np.sqrt(np.mean(np.sum((design @ fit - xy) ** 2, axis=1)))
    if rms <= 6:
        return fit


def evidence(t, times, points):
    a, b, c, d = times.searchsorted([t - 0.20, t - 0.018, t + 0.018, t + 0.20])
    left = slice(max(a, b - 7), b)
    right = slice(c, min(c + 7, d))
    first = segment(times[left] - t, points[left])
    last = segment(times[right] - t, points[right])
    if first is None or last is None:
        return "sparse", 0.0
    offset, change = first - last
    u = np.clip(-np.dot(offset, change) / max(1e-6, change @ change), -0.05, 0.05)
    if np.linalg.norm(offset + u * change) > 18:
        return "apart", 0.0
    speed = float(np.linalg.norm(change))
    return ("turn" if speed >= 150 else "smooth"), speed


def motion(row):
    path = path_for(row)
    times = row["frame_times_s"]
    ids = anchors(times, path)
    return np.array([times[i] for i in ids]), np.array([path[i] for i in ids])


def evaluate():
    tracks = index(read_rows(AUDIT / "weak/inputs.jsonl"))
    misses = load(OUT / "misses.json")
    report = {}
    for suite, key, ref, truth, signals, _, _, _ in groups():
        if suite == "historical":
            continue
        group = report.setdefault(suite, {"evidence": {}, "truth": {}, "calls": {}})
        row = tracks[key + "-bridge"]
        if ref["video_sha256"] != row["video_sha256"]:
            raise ValueError("Invalid track")
        time, xy = motion(row)
        track = signals["bridge"]
        base = [t for t, p in peaks(track, 0, 0.55) if valid(t, ref)]
        matched = found(truth, base)
        hard = {v["time_s"] for v in misses if v["id"] == key}
        table = {k: Counter() for k in ("matched", "unresolved", "other")}
        for i, t in enumerate(truth):
            kind, _ = evidence(t, time, xy)
            label = "matched" if i in matched else "unresolved" if t in hard else "other"
            table[label][kind] += 1
        group["evidence"][key] = table
        group["truth"][key] = truth
        group["calls"].setdefault("bridge", {})[key] = base
        # Test the same evidence on predicted peak times alone.
        for cutoff in (0.40, 0.10):
            calls = [
                t
                for t, p in peaks(track, 0, cutoff)
                if valid(t, ref) and (p >= 0.55 or evidence(t, time, xy)[0] == "turn")
            ]
            group["calls"].setdefault(str(cutoff), {})[key] = calls
    for group in report.values():
        group["scores"] = summarize(group.pop("truth"), group.pop("calls"))
    print(report)
    (OUT / "geometry.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    evaluate()
