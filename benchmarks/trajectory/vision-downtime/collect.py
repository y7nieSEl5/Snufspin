"""Export compact activity intervals from native results on the original video clock."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess

from score import union

REVIEW = Path(__file__).with_name("review.json")


def clock(path, review):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            sha.update(block)
    if sha.hexdigest() != review["video_sha256"]:
        raise ValueError(f"Unreviewed video at {path}")
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(path)])
    times = [float(frame["best_effort_timestamp_time"]) for frame in json.loads(raw)["frames"]]
    if (review["frames"] != [0, len(times) - 1] or times[0] != 0
            or any(a >= b for a, b in zip(times, times[1:]))):
        raise ValueError(f"Unexpected frame count or presentation clock for {path}")
    # Last frame ends one final PTS step later, matching the frozen review.
    times.append(round(2 * times[-1] - times[-2], 6))
    return times


def foreground(scores, mode):
    for i, row in enumerate(scores):
        if (len(row) != 7 or not all(0 <= p <= 1 for p in row)
                or not math.isclose(sum(row), 1, abs_tol=.001)):
            raise ValueError(f"Invalid E2E-Spot probabilities at frame {i}")
        peak = max(row[1:])
        if (peak > row[0] if mode == "argmax" else peak >= .01):
            yield i


def collect(pilot, runs, poses=None):
    review = json.loads(REVIEW.read_text())
    clocks = {clip: clock(pilot / clip / "clean.mp4", r) for clip, r in review.items()}
    tracked = json.loads(poses.read_text()) if poses else None
    if tracked is not None and tracked.keys() != clocks.keys():
        raise ValueError("Expected one tracked prediction per reviewed clip")
    result = {}
    for clip, times in clocks.items():
        raw = json.loads((runs / "rallyclip" / f"{clip}.json").read_text())
        if raw["pipeline_id"] != "frame_startend_heatmap" or raw["n_segments"] != len(raw["intervals"]):
            raise ValueError(f"Unexpected RallyClip output for {clip}")
        live = [(s["start_s"], s["end_s"]) for s in raw["intervals"]]
        result[clip] = dict(duration_s=times[-1],
                            downtime_s=[[times[i], times[j + 1]] for i, j in review[clip]["downtime_frames"]],
                            live_s={"rallyclip": union(live, times[-1])})
        if tracked is not None:
            head = tracked[clip]
            clock_hash = hashlib.sha256(json.dumps(times[:-1]).encode()).hexdigest()
            if (head["video_sha256"] != review[clip]["video_sha256"]
                    or head["timestamps_sha256"] != clock_hash
                    or head["fps"] != 5 or head["samples"] != 300):
                raise ValueError(f"Player video or sampling clock mismatch for {clip}")
            result[clip]["live_s"]["rallyclip-players"] = union(head["live_s"], times[-1])
    spot = runs / "spot"
    for size in ("002", "008"):
        with gzip.open(spot / f"{size}.score.json.gz") as stream:
            scores = json.load(stream)
        if scores.keys() != clocks.keys():
            raise ValueError("Missing or unexpected RGB clips")
        for mode in ("argmax", "recall"):
            path = spot / (size + (".json" if mode == "argmax" else ".recall.json.gz"))
            with (gzip.open(path) if mode == "recall" else path.open()) as stream:
                upstream = {v["video"]: {e["frame"] for e in v["events"]} for v in json.load(stream)}
            for clip, times in clocks.items():
                indices = list(foreground(scores[clip], mode))
                if len(scores[clip]) != len(times) // 2 or set(indices) != upstream[clip]:
                    raise ValueError(f"Frame coverage or foreground mismatch for {size} {clip} {mode}")
                for radius in (1, 1.5, 2):
                    key = f"spot-{size}-{mode}-{radius}s"
                    spans = [(times[2*i] - radius, times[2*i] + radius) for i in indices]
                    result[clip]["live_s"][key] = union(spans, times[-1])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--poses", type=Path, help="Calibrated temporal predictions from run_poses.py")
    args = parser.parse_args()
    print(json.dumps(collect(args.pilot, args.runs, args.poses), indent=2, allow_nan=False))
