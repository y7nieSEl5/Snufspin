"""Link actual contact windows to Stage 2. Keep incoming bounce and outgoing spin distinct."""

import argparse
import hashlib
import itertools
import json
import math
from bisect import bisect_left
from pathlib import Path

from proposals import reprojection
from score import read_rows


def windows(track, calls):
    if any(track[k] != calls[k] for k in ("video_sha256", "id")):
        raise ValueError("Wrong contact source")
    frames = track["frame_times_s"]
    times = [h["time_s"] for h in calls["hits"]]
    if any(not 0 <= t <= frames[-1] + 0.0001 for t in times) or any(
        a >= b for a, b in itertools.pairwise(times)
    ):
        raise ValueError("Invalid contact times")
    obs = track["samples"]
    ts = [s["time_s"] for s in obs]
    if any(a >= b for a, b in itertools.pairwise(ts)):
        raise ValueError("Unordered ball samples")
    for i, start in enumerate(times):
        stop = min(start + 3, times[i + 1] if i + 1 < len(times) else frames[-1] + 0.0001)
        # Hit timestamps are float32 in Rust. Snap comparisons at frame precision.
        first, last = bisect_left(ts, start - 0.0001), bisect_left(ts, stop - 0.0001)
        if i + 1 == len(times) and stop > frames[-1]:
            last = len(ts)
        points = [
            {"time_s": max(0.0, s["time_s"] - start), "pixel": s["pixel"]} for s in obs[first:last]
        ]
        if len(points) < 6 or points[-1]["time_s"] - points[0]["time_s"] < 0.10:
            yield None
            continue
        data = {
            "camera": track["camera"],
            "detections": points,
            "duration_s": points[-1]["time_s"],
            "score_frames": [],
            "pre_contact": None,
        }
        payload = json.dumps(
            [track["video_sha256"], start, stop, data], sort_keys=True, allow_nan=False
        )
        token = hashlib.sha256(payload.encode()).hexdigest()[:20]
        yield {"id": f"{track['id']}-{i}-{token}", "input": data}


def assess(shot, fit):
    if shot["id"] != fit["id"]:
        raise ValueError("Wrong physics window")
    result = {"method": fit["method"], "spin": None, "bounce_s": None, "airborne": False}
    points = fit["samples"]
    if len(points) < 6 or fit["method"] == "unresolved":
        return result
    rms = reprojection(fit, shot)
    if not math.isfinite(rms) or rms > 8:
        return result
    result["rms_px"] = rms
    if fit["method"] == "two_arc_ode":
        bounce = fit["refined_bounce_s"]
        if not 0 < bounce < shot["input"]["duration_s"]:
            raise ValueError("Invalid bounce time")
        result["bounce_s"] = bounce
        spin = fit["spin"]
        if spin["status"] in ("rpm_and_class", "class_only") and spin["class"] in (
            "flat",
            "slice",
            "topspin",
        ):
            result["spin"] = spin["class"]
    elif fit["method"] == "one_arc_spline" and fit["reason"] == "no_bounce_detected":
        # A volley requires positive evidence for continuous airborne flight.
        result["airborne"] = (
            points[0]["time_s"] <= 0.15
            and all(p["position_m"][2] > 0.20 for p in points)
            and max(b["time_s"] - a["time_s"] for a, b in itertools.pairwise(points)) <= 0.13
        )
        result["crossed"] = (points[0]["position_m"][0] - 11.885) * (
            points[-1]["position_m"][0] - 11.885
        ) < 0
        result["last_s"] = points[-1]["time_s"]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("track", "hits", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    (track,) = read_rows(args.track)
    (calls,) = read_rows(args.hits)
    with args.output.open("x") as f:
        for shot in windows(track, calls):
            if shot is not None:
                print(json.dumps(shot, allow_nan=False), file=f)
