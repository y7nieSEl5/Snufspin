"""Check the launch prior independently of the fitted network and its predictions."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from snufspin.court import DOUBLES_WIDTH, LENGTH, SERVICE_DISTANCE, SINGLES_WIDTH
from .stage2_benchmark import lines, read


def in_box(launch, landing):
    depth = (landing[0] - LENGTH / 2) * (1 if launch[0] < LENGTH / 2 else -1)
    side = landing[1] - DOUBLES_WIDTH / 2
    return (0 <= depth <= SERVICE_DISTANCE and abs(side) <= SINGLES_WIDTH / 2
            and side * (launch[1] - DOUBLES_WIDTH / 2) <= 0)


def target_outcome(launch, impact, serve):
    """Check the simulated first contact independently of the requested target."""
    depth = (impact[0] - LENGTH / 2) * (1 if launch[0] < LENGTH / 2 else -1)
    side = impact[1] - DOUBLES_WIDTH / 2
    if depth <= 0 or (serve and side * (launch[1] - DOUBLES_WIDTH / 2) > 0):
        return "wrong_half"
    long = depth > (SERVICE_DISTANCE if serve else LENGTH / 2)
    wide = abs(side) > SINGLES_WIDTH / 2
    if long and wide:
        return "long_and_wide"
    return "long" if long else "wide" if wide else "in"


def audit(dataset, split):
    report = read(dataset / "report.json")
    original = {}
    if not report.get("procedural_only"):
        for row in lines(Path(report["ad_shots"])):
            if row["split"] != split or not row["flight_supervision"]:
                continue
            path = row["trajectory"]
            p, q = path["positions_m"][:2]
            v = path["velocity_m_s"][0]
            dt = path["times_s"][1] - path["times_s"][0]
            drift = math.dist(v, [(b - a) / dt for a, b in zip(p, q)])
            original[row["id"]] = p, v, path["positions_m"][-1], drift
    groups = defaultdict(Counter)
    seen = set()
    focal, gaps, target_errors = [], [], []
    mounts, outcomes = Counter(), Counter()
    for ref, obs in zip(lines(dataset / f"{split}-reference.jsonl"),
                        lines(dataset / f"{split}-observations.jsonl"), strict=True):
        if ref["id"] != obs["id"]:
            raise ValueError("mismatched reference and observation")
        mounts[obs.get("mount", "oblique" if obs.get("oblique") else "baseline")] += 1
        track = obs["input"]
        focal.append(track["camera"]["focal_px"][0])
        if ref.get("contact_occluded"):
            pre = track["detections"][-1]["time_s"]
            post = track["outgoing_detections"][0]["time_s"]
            if not pre < ref["bounce_time_s"] < post or not 0.079999 <= post - pre <= 0.200001:
                raise ValueError(f"invalid occlusion on {ref['id']}")
            gaps.append(1000 * (post - pre))
        p = ref["incoming"]["positions_m"][0]
        src = ref["source_shot_id"]
        key = ref["launch_profile"]
        if src:
            key += "/" + ref["stroke"] + "/" + src.split("/")[2]
            start, velocity, end, _ = original[src]
            if (math.dist(p, start) > 1e-5 or
                    math.dist(ref["incoming"]["velocity_m_s"][0], velocity) > 1e-5):
                raise ValueError(f"launch mismatch on {src}")
            seen.add(src)
            if ref["stroke"] == "serve":
                groups[key]["original_last_sample_in_box"] += in_box(start, end)
        group = groups[key]
        group["flights"] += 1
        if src is None and report["format_version"] >= 5:
            target = ref["target"]
            error = math.dist(target["xy_m"], ref["impact_m"][:2])
            label = target_outcome(p, ref["impact_m"], ref["stroke"] == "serve")
            if label != target["outcome"] or not error <= report["target_tolerance_m"]:
                raise ValueError(f"target mismatch on {ref['id']}, got {label} at {error} m")
            speed = math.hypot(*ref["incoming"]["velocity_m_s"][0]) / 0.44704
            limit = {"groundstroke": 80, "serve": 130}.get(ref["stroke"])
            if limit is not None and speed > limit + 1e-4:
                raise ValueError(f"launch speed outside profile on {ref['id']}")
            top, side = (w * 60 / math.tau for w in ref["spin_rad_s"])
            if not (-2000 <= top <= 3000 and abs(side) <= 3000):
                raise ValueError(f"launch spin outside profile on {ref['id']}")
            group[label] += 1
            group["max_speed_mph"] = max(group["max_speed_mph"], speed)
            outcomes[label] += 1
            target_errors.append(error)
        x, y, _ = ref["impact_m"]
        group["beyond_far_baseline"] += x > LENGTH if p[0] < LENGTH / 2 else x < 0
        group["outside_doubles_width"] += y < 0 or y > DOUBLES_WIDTH
        if ref["stroke"] == "serve":
            group["resimulated_in_box"] += in_box(p, ref["impact_m"])
    errors = [original[src][3] for src in seen]
    return dict(flights=len(focal), mounts=mounts, outcomes=outcomes,
                target_error_m_p50_p95_max=(np.percentile(target_errors, [50, 95, 100]).tolist()
                                            if target_errors else None),
                focal_px=[min(focal), max(focal)],
                zoomed=sum(1750 <= f <= 1820 for f in focal), contact_gaps=len(gaps),
                gap_ms=[min(gaps), max(gaps)] if gaps else None, unique_ad=len(seen),
                velocity_first_interval_difference_m_s_p50_p95=(
                    np.percentile(errors, [50, 95]).tolist() if errors else None),
                groups=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("split", choices=("train", "validation", "test"))
    args = parser.parse_args()
    print(json.dumps(audit(args.dataset, args.split), indent=2, sort_keys=True))
