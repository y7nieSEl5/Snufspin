"""Summarize matched clean validation views from snufspin-shot audit-motion."""

import argparse
import json
from collections import Counter, defaultdict
from math import dist
from pathlib import Path
from statistics import mean, median

TRANSITIONS = {
    (False, True): "fixed",
    (True, True): "already_correct",
    (False, False): "still_wrong",
    (True, False): "regressed",
}
CONTROLS = (
    "baseline", "new", "mean_pixel", "optical_center",
    "mean_horizontal", "mean_vertical", "reversed_pixels",
    "fixed_clock", "fixed_clock_short_duration", "fixed_clock_long_duration",
)
FIELDS = (
    "signed_speed_error_kmh", "absolute_speed_error_kmh", "path_rmse_m", "velocity_rmse_m_s",
)


def view_scores(row):
    result = {"shot_id": row["shot_id"], "region": row["region"]}
    for name in ("baseline", "new"):
        prediction = row["predictions"][name]
        scores = {field: prediction[field] for field in FIELDS
                  if field != "absolute_speed_error_kmh"}
        scores["absolute_speed_error_kmh"] = abs(scores["signed_speed_error_kmh"])
        result[name] = scores
        result[f"{name}_correct_views"] = int(prediction["direction_correct"])
    result["transition"] = TRANSITIONS[
        bool(result["baseline_correct_views"]), bool(result["new_correct_views"])
    ]
    return result


def flight_scores(shot_id, rows):
    if len(rows) != 3 or len({row["region"] for row in rows}) != 3:
        raise ValueError(f"expected three distinct camera views for {shot_id}")
    result = {"shot_id": shot_id}
    for name in ("baseline", "new"):
        result[name] = {field: median(row[name][field] for row in rows) for field in FIELDS}
        result[f"{name}_correct_views"] = sum(row[f"{name}_correct_views"] for row in rows)
    result["transition"] = TRANSITIONS[
        result["baseline_correct_views"] >= 2, result["new_correct_views"] >= 2
    ]
    return result


def metrics(rows):
    if not rows:
        return {"count": 0}
    old_signed = [row["baseline"]["signed_speed_error_kmh"] for row in rows]
    new_signed = [row["new"]["signed_speed_error_kmh"] for row in rows]
    old_abs = [row["baseline"]["absolute_speed_error_kmh"] for row in rows]
    new_abs = [row["new"]["absolute_speed_error_kmh"] for row in rows]
    absolute_changes = [b - a for a, b in zip(old_abs, new_abs)]
    return {
        "count": len(rows),
        "unique_flights": len({row["shot_id"] for row in rows}),
        "baseline_medians": {field: median(row["baseline"][field] for row in rows) for field in FIELDS},
        "new_medians": {field: median(row["new"][field] for row in rows) for field in FIELDS},
        "median_paired_signed_change_kmh": median(b - a for a, b in zip(old_signed, new_signed)),
        "median_paired_absolute_change_kmh": median(absolute_changes),
        "mean_paired_absolute_change_kmh": mean(absolute_changes),
        "sum_paired_absolute_change_kmh": sum(absolute_changes),
        "absolute_error_worsened": sum(delta > 0 for delta in absolute_changes),
        "baseline_underestimates": sum(a < 0 for a in old_signed),
        "new_underestimates": sum(b < 0 for b in new_signed),
    }


def speed_groups(rows):
    return {"overall": metrics(rows)} | {
        label: metrics([row for row in rows if row["transition"] == label])
        for label in TRANSITIONS.values()
    }


def motion_summary(rows):
    approaching = [row for row in rows if row["truth_displacement_m"][0] > 0]
    away = [row for row in rows if row["truth_displacement_m"][0] < 0]
    recovered = [row for row in approaching if row["predictions"]["new"]["direction_correct"]]
    missed = [row for row in approaching if not row["predictions"]["new"]["direction_correct"]]

    def count(group, name):
        return sum(row["predictions"][name]["direction_correct"] for row in group)

    return {
        "approaching_views": len(approaching),
        "departing_views": len(away),
        "new_approaching_correct": len(recovered),
        "optical_center_agreement_with_one_second_threshold": sum(
            (row["duration_s"] >= 1.0)
            == (row["predictions"]["optical_center"]["displacement_m"][0] > 0)
            for row in rows
        ),
        "fixed_clock_duration_075_to_125_switches": sum(
            row["predictions"]["fixed_clock_short_duration"]["displacement_m"][0] < 0
            < row["predictions"]["fixed_clock_long_duration"]["displacement_m"][0]
            for row in rows
        ),
        "controls": {name: {
            "approaching_correct": count(approaching, name),
            "departing_correct": count(away, name),
            "kept_correct_approaching": count(recovered, name),
            "newly_correct_approaching": count(missed, name),
        } for name in CONTROLS},
        "means_by_camera_px": {
            region: {
                name: [median(row["mean_pixel"][i] for row in group if row["region"] == region)
                       for i in (0, 1)]
                for name, group in (("approaching", approaching), ("departing", away))
            } for region in sorted({row["region"] for row in rows})
        },
    }


def pair_summary(rows):
    by_region = defaultdict(list)
    for row in rows:
        by_region[row["region"]].append(row)
    comparisons = []
    for region, pairs in sorted(by_region.items()):
        toward, away = sorted(pairs, key=lambda row: -row["truth_displacement_m"][0])
        if not toward["truth_displacement_m"][0] > 0 > away["truth_displacement_m"][0]:
            raise ValueError(f"expected two directions in region {region}")
        results = {}
        for name in CONTROLS:
            a, b = (row["predictions"][name] for row in (toward, away))
            results[name] = {
                "toward_x0_m": a["launch_xyz_m"][0],
                "away_x0_m": b["launch_xyz_m"][0],
                "toward_vx_m_s": a["launch_velocity_m_s"][0],
                "away_vx_m_s": b["launch_velocity_m_s"][0],
                "launch_position_separation_m": dist(a["launch_xyz_m"], b["launch_xyz_m"]),
                "launch_velocity_separation_m_s": dist(a["launch_velocity_m_s"], b["launch_velocity_m_s"]),
            }
        comparisons.append({
            "region": region, "toward_id": toward["shot_id"], "away_id": away["shot_id"],
            "truth_toward_x0_m": toward["truth_launch_xyz_m"][0],
            "truth_away_x0_m": away["truth_launch_xyz_m"][0],
            "truth_toward_vx_m_s": toward["truth_launch_velocity_m_s"][0],
            "truth_away_vx_m_s": away["truth_launch_velocity_m_s"][0],
            "predictions": results,
        })
    return comparisons


def summarize(data):
    rows = data["validation"]
    views = [view_scores(row) for row in rows]
    by_flight = defaultdict(list)
    for row in views:
        by_flight[row["shot_id"]].append(row)
    flights = [flight_scores(shot_id, group) for shot_id, group in sorted(by_flight.items())]
    sign = {row["shot_id"]: row["truth_displacement_m"][0] > 0 for row in rows}
    return {
        "motion": motion_summary(rows),
        "previously_rendered_pair": pair_summary(data["previously_rendered_pair"]),
        "timestamp_matched_training_pair": pair_summary(data["timestamp_matched_training_pair"]),
        "speed_by_view": speed_groups(views),
        "speed_by_flight": speed_groups(flights),
        "new_correct_views_per_flight": {
            "approaching": Counter(row["new_correct_views"] for row in flights if sign[row["shot_id"]]),
            "departing": Counter(row["new_correct_views"] for row in flights if not sign[row["shot_id"]]),
        },
        "per_flight": flights,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("per_view", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = summarize(json.loads(args.per_view.read_text()))
    args.out.write_text(json.dumps(report, indent=2) + "\n")
