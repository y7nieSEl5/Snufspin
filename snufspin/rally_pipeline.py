"""Join frozen rally peaks to Stage 2 and classify on the original video clock."""
import argparse
from bisect import bisect_left
from collections import Counter
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmarks.trajectory.physlift.hybrid.trim_hits import select, windows
from .analysis_overlay import project
from .flight_evidence import player_window
from .select_shots import launch_penalty, write_rows
from .shot_classification import annotate, replay_hits
from .tracking import file_sha256
from .trajectory_selector import Peak, trajectories


def read(path):
    return json.loads(path.read_text())


def assemble(key, track, scores, pose, streams):
    clock = track["frame_times_s"]
    digest = track["video_sha256"]
    if any(r["video_sha256"] != digest for r in (scores, pose, *streams)):
        raise ValueError("Mismatched recording hashes")
    if track["id"] != key or pose["id"] != key or any(len(r["blobs"]) != len(clock) for r in streams):
        raise ValueError("Mismatched clip or detection count")
    if len(clock) < 2 or clock[0] != 0 or not np.all(np.diff(clock) > 0):
        raise ValueError("Invalid video clock")
    hits = sorted(set(select(scores, .86)))
    if hits != sorted(set(scores["hits_s"])) or any(not 0 <= t <= clock[-1] for t in hits):
        raise ValueError("Expected the frozen .86 detector and source clock")
    end = 2*clock[-1] - clock[-2]
    keep = windows(select(scores, .4), end, 2., 2.2, 2.5)
    events, options, poses = [], {}, {}
    for i, start in enumerate(hits):
        uid = f"{key}-{i+1:04}"
        # Never absorb the next contact or a second rally into the outgoing flight.
        stop = min(hits[i+1] if i+1 < len(hits) else end, start+3.5, end)
        duration = stop-start
        events.append(dict(id=uid, time_s=start, duration_s=duration))
        poses[uid] = player_window(pose["timestamps_s"], pose["frames"], start, duration)
        frames = []
        for j in range(bisect_left(clock, start), bisect_left(clock, stop)):
            frames.append([Peak(j, clock[j]-start, (x, y), p)
                           for stream in streams for x, y, p, *_ in stream["blobs"][j]])
        paths = trajectories(frames, track["camera"], duration)
        candidates = [[dict(time_s=p.time, pixel=p.xy) for p in path.points] for path in paths]
        anchor = [dict(time_s=p["time_s"]-start, pixel=p["pixel"]) for p in track["samples"]
                  if start <= p["time_s"] < stop]
        if len(anchor) >= 4:
            candidates.append(anchor)
        options[uid] = [dict(id=f"{uid}-{n}", input=dict(camera=track["camera"],
                         duration_s=duration, detections=points)) for n, points in enumerate(candidates)]
    return dict(id=key, video_sha256=digest, hits=events, keep_s=keep), options, poses


def quality(row, fit):
    """Rank by measured support for a compatible launch, never by spin or shot label."""
    samples = fit["samples"]
    if len(samples) < 4 or fit["speed_kmh"] is None or not np.isfinite(launch_penalty(fit, None)):
        return None
    inputs = row["input"]
    # Rust round-trips the same detection times through f32.
    points = {float(np.float32(p["time_s"])): p["pixel"] for p in inputs["detections"]}
    residuals = []
    for s in samples:
        pixel = project(inputs["camera"], s["position_m"])
        if pixel is None:
            return None
        residuals.append(np.linalg.norm(pixel - points[float(np.float32(s["time_s"]))]))
    radius = inputs["camera"]["image_size_px"][0] / 160
    if np.median(residuals) > radius:
        return None
    return sum(e <= radius for e in residuals), -np.median(residuals)


def display_fit(fit):
    # A constrained optimum on TOP_RANGE is not a measured RPM.
    spin = fit["spin"]
    rpm = spin.get("rpm")
    if rpm is not None and not -2000 < rpm < 3000:
        return dict(fit, spin={**spin, "status": "abstain", "rpm": None,
                               "class": None, "reason": "at_ode_bound"})
    return fit


def resolve(events, options, poses, predictions):
    accepted, shots, physics = [], {}, {}
    for event in events["hits"]:
        uid = event["id"]
        ranked = []
        for row in options[uid]:
            fit = predictions[row["id"]]
            score = quality(row, fit)
            if score is not None:
                ranked.append((score, row, fit))
        if not ranked:
            event["reason"] = "unsupported_launch" if options[uid] else "insufficient_observations"
            continue
        _, row, fit = max(ranked, key=lambda item: item[0])
        incoming = [p["position_m"][0] for p in fit["samples"]
                    if p["time_s"] <= fit["incoming_span_s"][1]+1e-5]
        event["direction"] = "incoming_to_far" if incoming[-1] > incoming[0] else "incoming_to_near"
        accepted.append(event)
        shots[uid] = dict(row, id=uid)
        physics[uid] = dict(display_fit(fit), id=uid, candidate=row["id"])
    annotate(accepted, shots, physics, poses)
    shown = replay_hits(accepted, physics)
    return shown, shots, physics


def analyze(root, key, output, binary, checkpoint):
    folder = root / "raw" / key
    video = folder / "clip.mp4"
    track = read(folder / "contact.jsonl")
    if file_sha256(video) != track["video_sha256"]:
        raise ValueError("Video differs from capture")
    streams = [read(folder / "candidates.json"), read(root / "hit-cache" / (key+".tile")),
               read(folder / "zoom.json")]
    events, options, poses = assemble(key, track, read(root / "hits" / (key+".json")),
                                      read(folder / (key+"-30.jsonl")), streams)
    output.mkdir(parents=True, exist_ok=False)
    rows = [row for group in options.values() for row in group]
    predictions = {}
    if rows:
        inputs, results = output/"candidates.jsonl", output/"fits.jsonl"
        write_rows(inputs, rows)
        subprocess.run([binary, "infer-real-physics", checkpoint, inputs, results], check=True)
        with results.open() as f:
            predictions = {r["id"]: r for r in map(json.loads, f)}
        if set(predictions) != {r["id"] for r in rows}:
            raise ValueError("Stage 2 returned mismatched shots")
    shown, shots, physics = resolve(events, options, poses, predictions)
    write_rows(output/"events.jsonl", [dict(events, hits=shown, detector_hits=events["hits"])])
    write_rows(output/"shots.jsonl", shots.values())
    write_rows(output/"physics.jsonl", physics.values())
    print(key, len(events["hits"]), "events,", len(shown), "shown,",
          Counter(physics[e["id"]]["method"] for e in shown), flush=True)
    from .rally_render import render
    render(video, track["frame_times_s"], events["keep_s"], shown, shots, physics, output/"replay.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("key")
    for name in ("output", "binary", "checkpoint"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    analyze(args.root, args.key, args.output, args.binary, args.checkpoint)
