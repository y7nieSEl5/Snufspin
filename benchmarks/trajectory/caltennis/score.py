"""Score a frozen two-view cohort on matched samples and measured bounce turns."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .geometry import project
from ..two_arc.ode_benchmark import speed_m_s
from ..two_arc.stage2_benchmark import lines, read


def smooth_speed(time, xyz):
    # A short polynomial fit keeps measurement noise out of the path length.
    centered = time - time.mean()
    curve = np.polynomial.polynomial.polyfit(centered, xyz, 2)
    smooth = np.polynomial.polynomial.polyval(centered, curve).T
    return 3.6 * speed_m_s(smooth, time)


def score_path(row, ref, prediction, camera):
    times = np.array(ref["time_s"])
    xyz = np.array(ref["xyz_m"])
    estimates = {round(p["time_s"], 5): p["position_m"] for p in prediction["samples"]}
    for name, first, last in (("incoming", 0, ref["incoming"]), ("outgoing", ref["incoming"], len(times))):
        idx = [i for i in range(first, last) if round(times[i], 5) in estimates]
        if len(idx) < 4:
            continue
        t = times[idx]
        fitted = np.array([estimates[round(value, 5)] for value in t])
        row[name + "_samples"] = len(idx)
        row[name + "_rmse_m"] = float(np.sqrt(np.mean(np.sum((fitted - xyz[idx])**2, axis=1))))
        center = np.array(camera["position_m"])
        row[name + "_depth_bias_m"] = float(np.mean(
            np.linalg.norm(fitted - center, axis=1) - np.linalg.norm(xyz[idx] - center, axis=1)))
        if name == "incoming" and len(idx) >= 8 and np.ptp(t) >= 0.25:
            row["reference_kmh"] = smooth_speed(t, xyz[idx])
            row["speed_error_kmh"] = abs(3.6 * speed_m_s(fitted, t) - row["reference_kmh"])


def score_tracking(row, ref, observations, prediction):
    samples = observations["detections"]
    t = np.array([p["time_s"] for p in samples])
    xy = np.array([p["pixel"] for p in samples])
    row["max_detection_gap_ms"] = 1000 * np.diff(t).max()
    refs = np.array(ref["time_s"])
    projected = project(observations["camera"], np.array(ref["xyz_m"]))
    r = np.searchsorted(refs, t).clip(1, len(refs) - 1)
    a, b = refs[r - 1], refs[r]
    supported = (t >= a) & (t <= b) & (b - a <= 0.10) & (r != ref["incoming"])
    interpolated = projected[r - 1] + ((t - a) / (b - a))[:, None] * (projected[r] - projected[r - 1])
    large = supported & (np.linalg.norm(xy - interpolated, axis=1) > 30)
    row["track_checked"] = int(supported.sum())
    row["track_outliers"] = int(large.sum())
    row["outliers_rejected"] = int((large & (np.array(prediction["confidence"]) < 0.45)).sum())


def score_view(ref, observation, prediction, joint):
    row = dict(id=prediction["id"], day=ref["day"], method=prediction["method"],
               reason=prediction["reason"], spin=prediction["spin"]["status"],
               subset="bounce" if "bounce_s" in ref else "airborne")
    row["focal_px"] = observation["camera"]["focal_px"][0]
    score_path(row, ref, prediction, observation["camera"])
    score_tracking(row, ref, observation, prediction)
    event = prediction["detected_bounce"]
    row["proposed"] = event is not None
    # An extrapolation can be emitted even when stereo never sees a turn.
    # Count those estimates separately from landings with measurable errors.
    row["landing_reported"] = prediction["landing_m"] is not None
    if "forecast_contact_m" in ref:
        row["subset"] = "truncated"
        if row["landing_reported"]:
            row["landing_error_m"] = float(np.linalg.norm(
                np.subtract(prediction["landing_m"][:2], ref["forecast_contact_m"][:2])))
        return row
    if "bounce_s" not in ref:
        return row
    if event:
        row["bounce_error_ms"] = 1000 * abs(event["time_s"] - ref["bounce_s"])
    if prediction["refined_bounce_s"] is not None:
        row["refined_error_ms"] = 1000 * abs(prediction["refined_bounce_s"] - ref["bounce_s"])
    if row["landing_reported"]:
        row["landing_error_m"] = float(np.linalg.norm(
            np.subtract(prediction["landing_m"][:2], ref["contact_m"][:2])))
    if joint and "fit" in joint:
        multi, single = joint["fit"]["spin"], prediction["spin"]
        if single["class"] is not None and multi["class"] is not None:
            row["class_agrees"] = single["class"] == multi["class"]
        if single["rpm"] is not None and multi["rpm"] is not None:
            row["rpm_difference"] = abs(single["rpm"] - multi["rpm"])
    return row


def summarize(rows):
    result = dict(views=len(rows), shots=len({row["id"][:-2] for row in rows}),
                  methods=Counter(row["method"] for row in rows),
                  reasons=Counter(row["reason"] for row in rows if row["reason"]),
                  spin=Counter(row["spin"] for row in rows),
                  proposals=sum(row["proposed"] for row in rows),
                  landing_reports=sum(row["landing_reported"] for row in rows),
                  within_one_frame=sum(row.get("bounce_error_ms", np.inf) <= 1000 / 59.94 for row in rows),
                  class_agreement=dict(agree=sum(row.get("class_agrees", False) for row in rows),
                                       scored=sum("class_agrees" in row for row in rows)))
    for field in ("track_checked", "track_outliers", "outliers_rejected"):
        result[field] = sum(row[field] for row in rows)
    for key in ("incoming_rmse_m", "outgoing_rmse_m", "incoming_depth_bias_m", "outgoing_depth_bias_m",
                "speed_error_kmh", "landing_error_m",
                "bounce_error_ms", "refined_error_ms", "rpm_difference", "max_detection_gap_ms"):
        observed = [row[key] for row in rows if key in row]
        if observed:
            result[key] = dict(n=len(observed), median=float(np.median(observed)),
                               p90=float(np.percentile(observed, 90)))
    return result


def score(root, split):
    refs = read(root / f"{split}-reference.json")
    joint_rows = [] if split == "truncated" else read(root / f"{split}-fits.json")
    joint = {row["id"]: row for row in joint_rows}
    if joint.keys() != {key for key, ref in refs.items() if "bounce_s" in ref}:
        raise ValueError("missing joint fits")
    inputs = lines(root / f"{split}-inputs.jsonl")
    predictions = lines(root / f"{split}-predictions.jsonl")
    rows = []
    for source, prediction in zip(inputs, predictions, strict=True):
        if prediction["id"] != source["id"]:
            raise ValueError("mismatched predictions")
        key = source["id"][:-2]
        rows.append(score_view(refs[key], source["input"], prediction, joint.get(key)))
    expected = {key + "-" + side for key in refs for side in "WE"}
    if len(rows) != len(expected) or {r["id"] for r in rows} != expected:
        raise ValueError("incomplete paired observations")
    report = dict(all_views=summarize(rows),
                  joint_methods=Counter(row.get("reason", "accepted") for row in joint_rows),
                  by_session={day: summarize([r for r in rows if r["day"] == day])
                              for day in sorted({r["day"] for r in rows})},
                  by_view={side: summarize([r for r in rows if r["id"].endswith(side)]) for side in "WE"})
    for subset in (("truncated",) if split == "truncated" else ("bounce", "airborne")):
        selected = [r for r in rows if r["subset"] == subset]
        report[subset] = summarize(selected)
        # When ODE coverage crosses 50%, the overall median may switch between
        # two very different error distributions. Keep both visible.
        report[subset]["by_method"] = {
            method: summarize([r for r in selected if r["method"] == method])
            for method in sorted({r["method"] for r in selected})
        }
        report[subset]["by_view"] = {
            side: summarize([r for r in selected if r["id"].endswith(side)]) for side in "WE"
        }
        report[subset + "_1750_1820"] = summarize(
            [r for r in selected if 1750 <= r["focal_px"] <= 1820])
    (root / f"{split}-summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (root / f"{split}-rows.json").write_text(json.dumps(rows, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=("validation", "test", "holdout", "blind", "truncated"))
    args = parser.parse_args()
    print(json.dumps(score(args.root, args.split)["all_views"], indent=2))
