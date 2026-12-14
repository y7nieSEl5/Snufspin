"""Optional contact evidence from player tracking in the calibrated ball image."""

import json

import numpy as np

from adapt_score import found, groups, pose_calls, valid
from score import index, read_rows
from stereo_score import summarize
from wasb_adapt import AUDIT, OUT, load


def wrist_times(track, report):
    """Only positive support from a visible wrist near a measured ball."""
    if not report:
        return []
    if report["video_sha256"] != track["video_sha256"] or report["id"] != track["id"]:
        raise ValueError("Wrong player sidecar")
    t = np.array([s["time_s"] for s in track["samples"]])
    xy = np.array([s["pixel"] for s in track["samples"]])
    evidence = []
    for u, frame in zip(report["timestamps_s"], report["frames"], strict=True):
        a, b = t.searchsorted([u - 0.055, u + 0.055])
        if a == b:
            continue
        for p in frame["near"] + frame["far"]:
            if not p["visible"]:
                continue
            _, top, _, bottom = p["box_xyxy_px"]
            height = bottom - top
            if height < 25:
                continue
            for x, y, confidence in p["keypoints"][9:11]:
                if (
                    confidence >= 0.5
                    and np.min(np.linalg.norm(xy[a:b] - [x, y], axis=1)) <= 0.65 * height
                ):
                    evidence.append(u)
                    break
    return sorted(set(evidence))


def trial():
    tracks = index(read_rows(AUDIT / "weak/inputs.jsonl"))
    misses = load(OUT / "misses.json")
    data = {}
    for suite, key, ref, labels, signals, _, _, _ in groups():
        if suite == "historical":
            continue
        table = data.setdefault(suite, {"truth": {}, "arms": {}, "rescued": {}, "visible": {}})
        table["truth"][key] = labels
        missing = {
            i
            for i, t in enumerate(labels)
            if any(r["id"] == key and r["time_s"] == t for r in misses)
        }
        pose = {}
        for variant in ("pose", "zoom"):
            name = "tripod" if suite == "tripod" else "elevated"
            info = index(read_rows(OUT / f"{name}-{variant}.jsonl"))[key]
            pose[variant] = info
            table["visible"][key + "-" + variant] = [
                len(info["frames"]),
                *[
                    sum(any(p["visible"] for p in f[s]) for f in info["frames"])
                    for s in ("near", "far")
                ],
            ]
        for track in ("original", "bridge", "extend"):
            row = dict(tracks[key + "-" + track], id=key)
            inputs = {"none": []}
            for variant, info in pose.items():
                inputs[variant + "_motion"] = info["motion_s"]
                inputs[variant + "_wrist"] = wrist_times(row, info)
            for cue, times in inputs.items():
                arm = track + "_" + cue
                calls = [t for t in pose_calls(signals[track], times) if valid(t, ref)]
                table["arms"].setdefault(arm, {})[key] = calls
                table["rescued"][arm] = table["rescued"].get(arm, 0) + len(
                    found(labels, calls) & missing
                )
    for name, table in data.items():
        table["scores"] = summarize(table.pop("truth"), table.pop("arms"))
        print(name, table["visible"])
        for arm, metrics in table["scores"].items():
            print(arm, metrics["matched"], metrics["calls"], metrics["f1"], table["rescued"][arm])
    (OUT / "pose-trial.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    trial()
