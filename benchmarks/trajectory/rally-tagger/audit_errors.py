"""Offline error attribution for fully reviewed clips and frozen stage2 fits."""

import argparse
import csv
import json
import math
import struct
from collections import Counter
from pathlib import Path
from statistics import linear_regression, median

from pilot import reviewed_labels
from score import index, match_pairs, read_rows

KINDS = ("hit", "bounce", "net")
GROUPS = ("matched", "live_fp", "downtime_fp")


def launch(samples, end):
    # speed_kmh is the incoming path average. Estimate the early tangent
    # separately, excluding rebounds and avoiding long extrapolations.
    start = samples[0]["time_s"]
    early = [p for p in samples if p["time_s"] <= min(start + .100, end)]
    if start > .150 or len(early) < 3:
        return {}
    lines = [linear_regression([p["time_s"] for p in early], axis)
             for axis in zip(*(p["position_m"] for p in early))]
    x, y, z = (line.intercept for line in lines)
    return dict(x0_m=x, y0_m=y, z0_m=z, early_kmh=3.6 * math.hypot(*(line.slope for line in lines)))


def diagnostics(shot, fit):
    cam = shot["camera"]
    ds = shot["detections"]
    rot = cam["world_to_camera"]
    fx, fy = cam["focal_px"]
    cx, cy = cam["principal_px"]
    # A ray on the horizon has zero court-space vertical component.
    a, b, c = rot[0][2] / fx, rot[1][2] / fy, rot[2][2]
    distances = [abs(a * (u - cx) + b * (v - cy) + c) / math.hypot(a, b)
                 for u, v in (d["pixel"] for d in ds)]
    speeds = [math.dist(u["pixel"], v["pixel"]) / (v["time_s"] - u["time_s"])
              for u, v in zip(ds, ds[1:])]
    row = dict(method=fit["method"], reason=fit["reason"], detections=len(ds),
               median_px_s=median(speeds), horizon_px=median(distances),
               horizon_height=median(distances) / cam["image_size_px"][1],
               incoming_avg_kmh=fit["speed_kmh"])
    samples = fit["samples"]
    if not samples:
        return row
    row.update(first_s=samples[0]["time_s"], **launch(samples, fit["incoming_span_s"][1]))
    # Rust serializes the same f32 times at different decimal precision.
    observed = {struct.pack("f", d["time_s"]): (d["pixel"], confidence)
                for d, confidence in zip(ds, fit["confidence"], strict=True)}
    errors, supported = [], []
    for p in samples:
        pixel, confidence = observed[struct.pack("f", p["time_s"])]
        delta = [x - y for x, y in zip(p["position_m"], cam["position_m"])]
        x, y, z = (sum(v * d for v, d in zip(axis, delta)) for axis in rot)
        if z <= .01:
            raise ValueError(f"Point behind camera in {fit['id']}")
        error = math.dist(pixel, (cx + fx * x / z, cy + fy * y / z))
        errors.append(error)
        if confidence >= .45:
            supported.append(error <= 8)
    row.update(projected=len(errors), median_error_px=median(errors),
               support_8px=sum(supported) / len(supported) if supported else None)
    return row


def audit_clip(clip, review, track, calls, shots, fits):
    times = track["timestamps_s"]
    if track["video_sha256"] != review["video_sha256"] or review["frames"] != [0, len(times) - 1]:
        raise ValueError(f"Expected a full review of the same video for {clip}")
    labels = reviewed_labels(clip, review, times)
    frames = {k: [e["frame"] for e in review["events"] if e["kind"] == k] for k in KINDS}
    if frames["hit"] != review["hit_frames"]:
        raise ValueError(f"Inconsistent hit frames in {clip}")
    truth = labels["hits_s"]
    predicted = [h["time_s"] for h in calls]
    pairs = dict(match_pairs(truth, predicted, .100))
    matched = set(pairs.values())
    missed = [i for i in range(len(truth)) if i not in pairs]
    extra = [j for j in range(len(calls)) if j not in matched]
    # Preserve every official match. Only pair the remaining calls and marks.
    nearby = {missed[i]: extra[j] for i, j in match_pairs(
        [truth[i] for i in missed], [predicted[j] for j in extra], .300)}
    measured = [times[d["frame"]] for d in track["ball_track"] if d["provenance"] == "measured"]
    misses = []
    for i in missed:
        t = truth[i]
        j = min(range(len(calls)), key=lambda j: abs(predicted[j] - t), default=None)
        offset = 1000 * (predicted[j] - t) if j is not None else None
        misses.append(dict(clip=clip, frame=frames["hit"][i], time_s=t,
                           paired_300ms=calls[nearby[i]]["id"] if i in nearby else None,
                           nearest_call=calls[j]["id"] if j is not None else None,
                           nearest_call_minus_mark_ms=offset,
                           detections_next_300ms=sum(t <= s <= t + .300 for s in measured),
                           inside_window=any(h["time_s"] <= t < h["time_s"] + shots[h["id"]]["input"]["duration_s"]
                                             for h in calls)))
    rows = []
    for j, h in enumerate(calls):
        t = h["time_s"]
        dead = any(a <= t < b for a, b in labels["downtime_s"])
        group = "matched" if j in matched else "downtime_fp" if dead else "live_fp"
        row = dict(clip=clip, id=h["id"], time_s=t, group=group, direction=h["direction"])
        for kind, marks in frames.items():
            f = min(marks, key=lambda f: abs(times[f] - t), default=None)
            row[kind + "_frame"] = f
            row[kind + "_delta_ms"] = 1000 * (t - times[f]) if f is not None else None
        row.update(diagnostics(shots[h["id"]]["input"], fits[h["id"]]))
        row["neighborhood_300ms"] = neighborhood(row, 300)
        row["flags"] = "|".join(name for name, reject in gates(row) if reject)
        rows.append(row)
    return rows, misses, truth


def neighborhood(row, contact_ms):
    return "+".join(k for k in KINDS if (d := row[k + "_delta_ms"]) is not None
                    and abs(d) <= (300 if k == "hit" else contact_ms)) or "none"


def gates(r):
    # Exploratory checks only. Missing launch estimates abstain on launch tests.
    unresolved = r["method"] == "unresolved"
    support = r.get("support_8px")
    poor = support is not None and support < .6
    yield "unresolved", unresolved
    yield "low_reprojection_support", poor
    yield "unresolved_or_low_support", unresolved or poor
    yield "outside_padded_court", "x0_m" in r and not (
        -3 <= r["x0_m"] <= 26.77 and -3 <= r["y0_m"] <= 13.97 and 0 <= r["z0_m"] <= 3.5)
    sign = 1 if r["direction"] == "incoming_to_far" else -1
    yield "wrong_half_by_1m", "x0_m" in r and sign * (r["x0_m"] - 23.77 / 2) > 1
    yield "early_speed_outside_20_210_kmh", "early_kmh" in r and not 20 <= r["early_kmh"] <= 210
    for pct in (.5, 1, 2):
        yield f"horizon_{pct}pct", r["horizon_height"] <= pct / 100
    yield "fast_900px_s", r["median_px_s"] >= 900
    yield "unresolved_or_horizon_1pct", unresolved or r["horizon_height"] <= .01


def summarize(rows, misses, truth):
    report = {}
    for group in GROUPS:
        subset = [r for r in rows if r["group"] == group]
        stats = dict(count=len(subset), methods=Counter(r["method"] for r in subset))
        for field in ("first_s", "x0_m", "y0_m", "z0_m", "early_kmh", "incoming_avg_kmh",
                      "median_error_px", "support_8px", "median_px_s", "horizon_px"):
            values = sorted(r[field] for r in subset if r.get(field) is not None)
            if values:
                stats[field] = dict(n=len(values), median=median(values), low=values[0], high=values[-1])
        report[group] = stats
    for ms in (100, 300):
        report[f"live_fp_hit300_contact{ms}"] = {
            k: Counter(neighborhood(r, ms) for r in rows if r["clip"] == k and r["group"] == "live_fp")
            for k in truth}
    report["misses"] = dict(count=len(misses), paired_300ms=sum(bool(m["paired_300ms"]) for m in misses))
    # Score retained calls again in case a different prediction can take a match.
    report["reject_if"] = {}
    reasons = {r["id"]: dict(gates(r)) for r in rows}
    for rule in next(iter(reasons.values()), {}):
        removed = [r for r in rows if reasons[r["id"]][rule]]
        discard = {r["id"] for r in removed}
        n = len(rows) - len(discard)
        tp = sum(len(match_pairs(refs, [r["time_s"] for r in rows
                                        if r["clip"] == k and r["id"] not in discard], .1))
                 for k, refs in truth.items())
        total = sum(map(len, truth.values()))
        report["reject_if"][rule] = dict(removed=Counter(r["group"] for r in removed),
                                         retained=n, matched=tp, precision=tp / n if n else None,
                                         recall=tp / total if total else None)
    return report


def audit(pilot, predictions, review, output):
    labels = json.loads(review.read_text())
    events, shots, fits = (index(read_rows(predictions / (name + ".jsonl")))
                           for name in ("events", "shots", "physics"))
    ids = [h["id"] for row in events.values() for h in row["hits"]]
    if (events.keys() != labels.keys() or len(ids) != len(shots)
            or set(ids) != shots.keys() or shots.keys() != fits.keys()):
        raise ValueError("Reviews, clips, shots and physics results must correspond one-to-one")
    rows, misses, truth = [], [], {}
    for clip, marks in labels.items():
        track = json.loads((pilot / clip / "track.json").read_text())
        calls, lost, truth[clip] = audit_clip(clip, marks, track, events[clip]["hits"], shots, fits)
        rows.extend(calls)
        misses.extend(lost)
    report = summarize(rows, misses, truth)
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (("calls", rows), ("misses", misses)):
        with (output / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=dict.fromkeys(k for r in records for k in r))
            writer.writeheader()
            writer.writerows(records)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--review", type=Path, default=Path(__file__).with_name("reviewed.json"))
    args = parser.parse_args()
    audit(args.pilot, args.predictions, args.review, args.output)
