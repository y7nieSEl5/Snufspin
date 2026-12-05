"""Audit AD spline tails by stroke, with a separate targeted lob sample."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path

import numpy as np

from benchmarks.trajectory.ad_representations import TARGETS, oracle_flight, read_flight, write_json


SPLINES = ("spline_4", "spline_5", "spline_6")


def summarize_tails(rows):
    return {
        "shots": len(rows),
        "models": {
            model: {
                metric: {
                    "p95": float(np.percentile([row["models"][model][metric] for row in rows], 95)),
                    "max": max(row["models"][model][metric] for row in rows),
                    "above_target": sum(row["models"][model][metric] > limit for row in rows),
                }
                for metric, limit in TARGETS.items()
            }
            for model in SPLINES
        },
        "four_to_five_path": {
            "four_missed_five_met": sum(
                row["models"]["spline_4"]["path_rmse_m"] > TARGETS["path_rmse_m"] >=
                row["models"]["spline_5"]["path_rmse_m"] for row in rows
            ),
            "five_improved": sum(
                row["models"]["spline_5"]["path_rmse_m"] < row["models"]["spline_4"]["path_rmse_m"] for row in rows
            ),
        },
    }


def grouped_tails(rows, component):
    groups = sorted({row["shot"].split("/")[component] for row in rows})
    return {group: summarize_tails([row for row in rows if row["shot"].split("/")[component] == group])
            for group in groups}


def worst_cases(rows):
    cases = []
    for stroke in sorted({row["shot"].split("/", 1)[0] for row in rows}):
        group = [row for row in rows if row["shot"].split("/", 1)[0] == stroke]
        for metric in TARGETS:
            row = max(group, key=lambda row: row["models"]["spline_4"][metric])
            cases.append({
                "stroke": stroke,
                "metric": metric,
                "shot": row["shot"],
                "errors": {model: row["models"][model][metric] for model in SPLINES},
            })
    return cases


def audit(oracle_path, supplemental):
    oracle = json.loads(oracle_path.read_bytes())
    rows = oracle["per_shot"]
    original = {row["shot"] for cohort in rows.values() for row in cohort}
    revision, *names = supplemental.read_text().splitlines()
    if revision != oracle["dataset"]["revision"] or any(not name.startswith("lob/") for name in names):
        raise ValueError("expected a lob sample from the original archive revision")
    supplemental_rows, exclusions = [], Counter()
    for shot in names:
        if shot in original:
            exclusions["overlaps_original"] += 1
            continue
        path = supplemental.parent / "flights" / (shot.replace("/", "__") + ".npz")
        flight, reason = read_flight(shot, path)
        if flight is None:
            exclusions[reason] += 1
            continue
        supplemental_rows.append(oracle_flight(flight, oracle["fixed_quadratic_drag_per_m"]))
    lob = summarize_tails(supplemental_rows)
    original_lobs = [row for row in rows["test"] if row["shot"].startswith("lob/")]
    carry_five = (
        summarize_tails(original_lobs)["models"]["spline_4"]["path_rmse_m"]["p95"] > TARGETS["path_rmse_m"]
        and lob["models"]["spline_4"]["path_rmse_m"]["p95"] > TARGETS["path_rmse_m"]
        and lob["four_to_five_path"]["four_missed_five_met"] >= max(2, ceil(0.05 * lob["shots"]))
    )
    return {
        "oracle_sha256": sha256(oracle_path.read_bytes()).hexdigest(),
        "lob_manifest_sha256": sha256(supplemental.read_bytes()).hexdigest(),
        "targets": TARGETS,
        "original": {cohort: grouped_tails(shots, 0) for cohort, shots in rows.items()},
        "original_test_worst": worst_cases(rows["test"]),
        "supplemental_lobs": {
            "all": lob,
            "by_direction": grouped_tails(supplemental_rows, 1),
            "exclusions": dict(exclusions),
            "worst": worst_cases(supplemental_rows),
        },
        "camera_spline_controls": [4, 5, 6] if carry_five else [4, 6],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("lob_sample", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, audit(args.oracle, args.lob_sample))
