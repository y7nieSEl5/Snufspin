"""Opt-in replay diagnostics. Never modify the source fits or re-use a rescue."""
import json
from pathlib import Path

import numpy as np

from snufspin.player_context import _grounded
from .rk4 import case, refine
from .fit import Contact, shared, solve


def player(event, poses):
    side = event.get("pose_side")
    track = event.get("contact_track_id")
    if not side or track is None:
        return None
    points = [(p["x_m"], p["y_m"]) for t, frame in poses.get(event["id"], ())
              if abs(t) <= .08 for p in frame[side]
              if p["track_id"] == track and _grounded(p)
              and p.get("x_m") is not None and p.get("y_m") is not None]
    if len(points) >= 2 and np.max(np.ptp(points, axis=0)) < 1.5:
        return tuple(np.median(points, axis=0))
    return None


def connected(left, right):
    gap = right["time_s"]-left["time_s"]
    return (not left.get("net_terminated") and .18 < gap < 3.5
            and abs(gap-left["duration_s"]) < .001
            and {left.get("direction"), right.get("direction")} ==
            {"incoming_to_near", "incoming_to_far"})


def anchors(events, i, fits, poses, detections):
    event = events[i]
    end = event["duration_s"]
    if not detections:
        return
    if detections[0]["time_s"] <= .16:
        hitter = player(event, poses)
        prior = None
        if i and connected(events[i-1], event):
            prev = events[i-1]
            prior = shared(fits[prev["id"]], prev["duration_s"], True)
        if hitter is not None or prior is not None:
            yield Contact(0., hitter, prior)
    if end-detections[-1]["time_s"] > .18:
        return
    if event.get("net_terminated"):
        yield Contact(end, net=True)
    elif i+1 < len(events) and connected(event, events[i+1]):
        other = events[i+1]
        receiver = player(other, poses)
        prior = shared(fits[other["id"]], 0., False)
        if receiver is not None or prior is not None:
            yield Contact(end, receiver, prior)


def swing(event, poses, fit):
    """Vertical wrist motion relative to the shoulder in body heights."""
    pose = (fit.get("classification") or {}).get("pose") or {}
    track = event.get("contact_track_id")
    if (track is None or pose.get("track_id") != track or pose.get("overhead")
            or pose.get("hand") not in ("left", "right")):
        return None
    wrist = 10 if pose["hand"] == "right" else 9
    halves = [[], []]
    for t, frame in poses.get(event["id"], ()):
        if not .025 <= abs(t) <= .125:
            continue
        for p in frame[event["pose_side"]]:
            if p["track_id"] != track or not p["visible"] or not p.get("keypoints"):
                continue
            shoulder, hand = (p["keypoints"][i] for i in (wrist-4, wrist))
            height = p["box_xyxy_px"][3]-p["box_xyxy_px"][1]
            if min(shoulder[2], hand[2]) >= .5 and height >= 25:
                halves[int(t > 0)].append((shoulder[1]-hand[1])/height)
    if min(map(len, halves)) < 2:
        return None
    rise = np.median(halves[1])-np.median(halves[0])
    if rise > .15:
        return [150, 100]
    if rise < -.15:
        return [-120, 80]
    return [0, 60] if abs(rise) < .06 else None


def diagnostics(events, shots, fits, poses, seeds, binary=None):
    for i, event in enumerate(events):
        uid = event["id"]
        fit = fits[uid]
        if fit["method"] != "one_arc_spline" and not event.get("net_terminated"):
            continue
        src = shots[uid]["input"]
        obs = src["detections"]
        contacts = list(anchors(events, i, fits, poses, obs))
        row = dict(id=uid, players=sum(c.player is not None for c in contacts),
                   neighbors=sum(c.neighbor is not None for c in contacts),
                   net=any(c.net for c in contacts), speed_kmh=None)
        seed = seeds.get(fit.get("candidate"), fit)
        if seed["method"] != "one_arc_spline" or seed.get("detected_bounce"):
            yield dict(row, reason="missing_airborne_seed")
            continue
        if event.get("net_terminated") and not row["net"]:
            yield dict(row, reason="missing_net_support")
            continue
        if binary is not None:
            points = []
            for c in contacts:
                if c.net:
                    continue
                endpoint = events[i + int(c.time > 0)]
                label = fits[endpoint["id"]].get("classification") or {}
                overhead = (label.get("pose") or {}).get("overhead") or label.get("family") in ("serve", "overhead")
                points.append(dict(time=c.time, player=c.player, overhead=bool(overhead),
                                   neighbor=c.neighbor[0].tolist() if c.neighbor else None,
                                   neighbor_velocity=c.neighbor[1].tolist() if c.neighbor else None))
            t = np.array([d["time_s"] for d in obs])
            prior = swing(event, poses, fit) if any(c.time == 0 and c.player for c in contacts) else None
            job = case(uid, src, seed, points, t, event["duration_s"] if row["net"] else None, prior)
            if job is None:
                yield dict(row, reason="insufficient_seed")
                continue
            result = refine(binary, [job])[uid]
            if "samples" in result:
                path = np.array([s["position_m"] for s in result["samples"]])
                row["speed_kmh"] = 3.6*np.linalg.norm(np.diff(path, axis=0), axis=1).sum()/np.ptp(t)
            yield {**row, **result, "sweep_prior_rad_s": prior}
            continue
        solution = solve(src["camera"], obs, seed, contacts)
        if solution is None:
            yield dict(row, reason="rejected")
            continue
        t = np.array([d["time_s"] for d in obs])
        path = solution(t)
        speed = 3.6*np.linalg.norm(np.diff(path, axis=0), axis=1).sum()/np.ptp(t)
        yield dict(row, speed_kmh=speed, samples=[
            dict(time_s=s, position_m=p.tolist()) for s, p in zip(t, path)])


if __name__ == "__main__":
    # Replay existing exports without player streams. Recreate withheld seeds.
    import sys
    from .simulated import predict
    root, binary, model = sys.argv[1:]
    for folder in sorted(Path(root).iterdir()):
        events = json.loads((folder/"events.jsonl").read_text())["hits"]
        def load(name):
            with open(folder/(name+".jsonl")) as stream:
                return {r["id"]: r for r in map(json.loads, stream)}
        shots, fits = load("shots"), load("physics")
        rows = [(uid, r["input"]) for uid, r in shots.items() if len(r["input"]["detections"]) >= 4]
        seeds = predict(rows, binary, model, folder.name, one_arc_seed=True)
        for uid, fit in fits.items():
            fit["candidate"] = uid
        for row in diagnostics(events, shots, fits, {}, seeds, binary):
            row.pop("samples", None)
            print(json.dumps(row))
