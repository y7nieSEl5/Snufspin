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
from .court import LENGTH
from .flight_evidence import player_window
from .select_shots import launch_penalty, write_rows
from .serve_opening import confirmed, proposals, toss
from .players import with_continuity
from .stroke_pose import add_hand_arguments
from .shot_classification import annotate, contact_player
from .tracking import file_sha256
from .trajectory_selector import Peak, trajectories


def read(path):
    return json.loads(path.read_text())


def recover_boundaries(hits, peaks, nets):
    """Bridge one missing shot only within an already established rally."""
    recovered = {}
    for i, (a, b) in enumerate(zip(hits, hits[1:])):
        if not 2.2 < b-a <= 3.5 or any(a < t < b for t in nets):
            continue
        left = i > 0 and .35 <= a-hits[i-1] <= 2.2 and not any(hits[i-1] < t <= a for t in nets)
        right = i+2 < len(hits) and .35 <= hits[i+2]-b <= 2.2 and not any(b <= t < hits[i+2] for t in nets)
        if not (left and right):
            continue
        candidates = [(score, t) for t, score in peaks if .70 <= score < .86
                      and .4 <= t-a <= 2.2 and .4 <= b-t <= 2.2]
        if candidates:
            score, t = max(candidates)
            recovered[t] = score
    return recovered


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
    nets = sorted(t for t, score in scores.get("net") or [] if score >= .5)
    recovered = recover_boundaries(hits, scores.get("hit_peaks", []), nets)
    ids = {t: f"{key}-{i+1:04}" for i, t in enumerate(hits)}
    for i, t in enumerate(recovered):
        ids[t] = f"{key}-recovered-{i+1:04}"
    hits = sorted(ids)
    events, options, poses = [], {}, {}
    player_frames = with_continuity(pose["timestamps_s"], pose["frames"])

    def window(uid, start, following):
        # Never absorb the next contact or a second rally into the outgoing flight.
        stop = min(following, start+3.5, end)
        net = next((t for t in nets if start+.08 <= t < stop), None)
        if net is not None:
            stop = net
        duration = stop-start
        event = dict(id=uid, time_s=start, duration_s=duration, persistent=True)
        if net is not None:
            event.update(net_terminated=True, net_s=net)
        if start in recovered:
            event.update(recovered=True, peak=recovered[start])
        poses[uid] = player_window(pose["timestamps_s"], player_frames, start, duration)
        around = [dict(time_s=p["time_s"]-start, pixel=p["pixel"]) for p in track["samples"]
                  if start-.12 <= p["time_s"] <= min(start+.15, stop)]
        event["contact_observations"] = around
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
        return event

    for i, start in enumerate(hits):
        events.append(window(ids[start], start, hits[i+1] if i+1 < len(hits) else end))

    trials = []
    for start, evidence in proposals(hits, scores, nets):
        index = bisect_left(hits, start)
        following = hits[index] if index < len(hits) else end
        if "toss_s" in evidence:
            original = evidence["toss_s"]
            points = [p for p in track["samples"] if original <= p["time_s"] <= start]
            sides = [side for side, x in (("near", 0.), ("far", LENGTH))
                     if toss(track["camera"], points, original, start, x)]
            if not sides:
                continue
            evidence.update(replaces=ids[original], toss_sides=sides)
        uid = f"{key}-opening-{len(trials)+1:04}"
        trial = window(uid, start, following)
        trial["opening_check"] = evidence
        trials.append(trial)
    return dict(id=key, video_sha256=digest, camera=track["camera"], hits=events,
                opening_trials=trials, keep_s=keep), options, poses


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


def withhold(fit, reason):
    return dict(fit, method="unresolved", reason=reason, samples=[], incoming_span_s=None,
                speed_kmh=None, landing_m=None, refined_bounce_s=None, detected_bounce=None,
                spin={"status": "abstain", "rpm": None, "class": None})


def _apply_openers(events, trials, options, poses, predictions):
    # Evaluate each alternative independently before modifying the chronology.
    # Only opening gaps are eligible, so no preceding flight needs shortening.
    chosen = []
    for trial in sorted(trials, key=lambda e: -e["opening_check"]["peak"]):
        uid = trial["id"]
        start = trial["time_s"]
        evidence = trial["opening_check"]
        old = evidence.get("replaces")
        if any(abs(e["time_s"]-start) <= 3.5 or (old and e["id"] == old) for e in chosen):
            continue
        hit = dict(trial)
        _, shots, physics = _resolve_windows(dict(hits=[hit], camera=events["camera"]), options, poses, predictions)
        if not confirmed(hit, shots[uid]["input"], physics[uid], poses[uid]):
            continue
        if old:
            original = next(e for e in events["hits"] if e["id"] == old)
            events["hits"].remove(original)
            trial["id"] = old
            options[old], poses[old] = options[uid], poses[uid]
        else:
            trial["recovered"] = True
        trial["confirmed_serve"] = True
        chosen.append(trial)
    events["hits"].extend(chosen)
    events["hits"].sort(key=lambda e: e["time_s"])


def resolve(events, options, poses, predictions, hands=None):
    trials = events.pop("opening_trials", [])
    if trials:
        _apply_openers(events, trials, options, poses, predictions)
    return _resolve_windows(events, options, poses, predictions, hands)


def _resolve_windows(events, options, poses, predictions, hands=None):
    shots, physics = {}, {}
    for event in events["hits"]:
        uid = event["id"]
        ranked = []
        for row in options[uid]:
            fit = predictions[row["id"]]
            score = quality(row, fit)
            if score is not None:
                ranked.append((score, row, fit))
        if ranked:
            _, row, fit = max(ranked, key=lambda item: item[0])
            fit = dict(display_fit(fit), id=uid, candidate=row["id"])
            inputs = dict(row["input"])
            if not 0 <= fit["samples"][0]["position_m"][2] <= 4:
                fit = withhold(fit, "invalid_launch_height")
            elif fit.get("method") == "one_arc_spline" and fit.get("reason") != "no_bounce_detected":
                fit = withhold(fit, fit.get("reason") or "failed_ode")
        else:
            reason = "unsupported_launch" if options[uid] else "insufficient_observations"
            inputs = (dict(options[uid][0]["input"]) if options[uid] else
                      dict(duration_s=event["duration_s"], camera=events["camera"], detections=[]))
            fit = withhold(dict(id=uid), reason)
        # Prefer linked outgoing measurements over a noisy anchor on the same frames.
        if (event.get("net_terminated") and fit["samples"]
                and fit["samples"][0]["time_s"] > .15):
            # A late fragment can begin on the wrong side. Use the leading
            # linked 2D candidate independently of any depth solution.
            row = options[uid][0]
            inputs = dict(row["input"])
            fit = withhold(dict(id=uid, candidate=row["id"], stroke=predictions[row["id"]].get("stroke")),
                           "late_net_fragment")
        around = event.get("contact_observations", [])
        outgoing = [p for p in inputs["detections"] if p["time_s"] <= .15]
        if len(outgoing) >= 2:
            around = [p for p in around if p["time_s"] < 0] + outgoing
        player = contact_player(poses[uid], around)
        if player:
            event["pose_side"], event["contact_track_id"] = player
        side = event.get("pose_side")
        if side:
            inputs["contact_track_id"] = event["contact_track_id"]
        if fit["samples"]:
            incoming = [p["position_m"][0] for p in fit["samples"]
                        if p["time_s"] <= fit["incoming_span_s"][1]+1e-5]
            launch = "near" if incoming[-1] > incoming[0] else "far"
            if side and side != launch:
                fit = withhold(fit, "conflicting_hitter")
            side = side or launch
        if event.get("net_terminated"):
            if fit.get("refined_bounce_s") is not None:
                fit = withhold(fit, "conflicting_net_bounce")
            fit.update(landing_m=None, spin={"status": "abstain", "rpm": None, "class": None})
        if not fit["samples"]:
            event["reason"] = fit["reason"]
        event["direction"] = {"near": "incoming_to_far", "far": "incoming_to_near"}.get(side, "unknown")
        shots[uid] = dict(id=uid, input=inputs)
        physics[uid] = fit
    annotate(events["hits"], shots, physics, poses, hands)
    for event in events["hits"]:
        uid = event["id"]
        fit = physics[uid]
        review = event.get("review_reason")
        if review:
            physics[uid] = withhold(fit, review)
            event["reason"] = review
    return events["hits"], shots, physics


def analyze(root, key, output, binary, checkpoint, hands=None):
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
    detector_hits = [e for e in events["hits"] if not e.get("recovered")]
    shown, shots, physics = resolve(events, options, poses, predictions, hands)
    write_rows(output/"events.jsonl", [dict(events, hits=shown, detector_hits=detector_hits)])
    write_rows(output/"shots.jsonl", shots.values())
    write_rows(output/"physics.jsonl", physics.values())
    print(key, len(detector_hits), "events,", len(shown), "shown,",
          Counter(physics[e["id"]]["method"] for e in shown), flush=True)
    from .rally_render import render
    render(video, track["frame_times_s"], events["keep_s"], shown, shots, physics, output/"replay.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("key")
    for name in ("output", "binary", "checkpoint"):
        parser.add_argument(name, type=Path)
    add_hand_arguments(parser)
    args = parser.parse_args()
    analyze(args.root, args.key, args.output, args.binary, args.checkpoint,
            dict(near=args.near_hand, far=args.far_hand))
