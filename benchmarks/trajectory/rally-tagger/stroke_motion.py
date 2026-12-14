"""Estimate hitter, racket side and handedness from tracked people and the ball."""

import itertools
import math
from collections import Counter, defaultdict
from statistics import median

import numpy as np


def torso(player):
    if not player["visible"]:
        return None
    points = np.asarray(player["keypoints"])
    joints = [i for i in (5, 6, 11, 12) if points[i, 2] >= 0.4]
    if len(joints) < 3:
        return None
    center = np.mean(points[joints, :2], axis=0)
    _, top, _, foot = player["box_xyxy_px"]
    height = foot - top
    if player["edge_clipped"] and len(joints) == 4:
        height = max(
            height, 3 * np.linalg.norm(points[5:7, :2].mean(0) - points[11:13, :2].mean(0))
        )
    if height < 30:
        return None
    wrists = {
        hand: (points[i, :2] - center) / height
        for i, hand in ((9, "left"), (10, "right"))
        if points[i, 2] >= 0.4
    }
    return center, height, wrists


def player_evidence(samples, ball, side):
    """Score a single slot without pooling joints from different players."""
    speeds = defaultdict(list)
    for (ta, _, (_, _, wa)), (tb, _, (_, _, wb)) in itertools.pairwise(samples):
        dt = tb - ta
        if not 0.02 <= dt <= 0.135:
            continue
        for hand in wa.keys() & wb.keys():
            speeds[hand].append(float(np.linalg.norm(wb[hand] - wa[hand]) / dt))
    if not speeds:
        return None
    velocity = {h: float(np.quantile(v, 0.8)) for h, v in speeds.items()}
    fast = max(velocity.values())
    # Project each observed ball onto a body-relative frame near contact.
    observations = []
    for dt, pixel in ball:
        u, _, (center, h, w) = min(samples, key=lambda s: abs(dt - s[0]))
        if abs(dt - u) > 0.075 or not w:
            continue
        q = (pixel - center) / h
        if abs(q[0]) > 1.1 or abs(q[1]) > 0.80:
            continue
        distance = min(float(np.linalg.norm(q - pt)) for pt in w.values())
        if distance > 0.84:
            continue
        observations.append((distance + 1.7 * abs(dt), dt, q, w))
    if len(observations) < 2:
        return None
    best = sorted(observations, key=lambda r: r[0])[:5]
    if min(abs(v[1]) for v in best) > 0.10:
        return None
    distance = median(v[0] for v in best)
    score = math.exp(-2 * distance) * (0.55 + 0.45 * min(1, fast / 2.5))
    # From a baseline camera, the nearer receiver's right is image right.
    direction = 1 if side == "near" else -1
    offsets = [direction * float(v[2][0]) for v in best]
    dx = median(offsets)
    dy = median(float(v[2][1]) for v in best)
    wrist_side = []
    votes = []
    for dt, p, (_, _, w) in samples:
        if -0.22 <= dt <= 0.065 and w:
            close = min(w, key=lambda k: float(np.linalg.norm(w[k] - [direction * dx, dy])))
            wrist_side.append(direction * float(w[close][0]))
            if len(w) == 2 and np.linalg.norm(w["right"] - w["left"]) > 0.24:
                other = "left" if close == "right" else "right"
                if np.linalg.norm(w[close] - [direction * dx, dy]) + 0.13 < np.linalg.norm(
                    w[other] - [direction * dx, dy]
                ):
                    votes.append(close)
    if not wrist_side:
        return None
    wrist = median(wrist_side)
    lateral = None
    if (
        dy > -0.35
        and abs(dx) >= 0.15
        and dx * wrist > 0
        and abs(wrist) > 0.055
        and all(u * dx > 0 for u in offsets)
    ):
        lateral = "right" if dx > 0 else "left"
    vote = None
    if len(votes) >= 2:
        name, count = Counter(votes).most_common(1)[0]
        if count >= 0.75 * len(votes) and velocity.get(name, 0) > 1.15:
            vote = name
    p = min(samples, key=lambda v: abs(v[0]))[1]
    return {
        "track_id": p["track_id"],
        "side": side,
        "score": score,
        "contact_side": lateral,
        "hand_vote": vote,
        "dx": dx,
        "dy": dy,
        "wrist": wrist,
        "speed": fast,
    }


def evidence(track, report, times):
    if track["video_sha256"] != report["video_sha256"] or track["id"] != report["id"]:
        raise ValueError("Wrong pose source")
    camera = track["camera"]
    cx = camera["position_m"][0]
    if 0 <= cx <= 23.77:
        raise ValueError("Expected an end court camera")
    near_slot = "near" if cx < 0 else "far"
    clock = np.asarray(report["timestamps_s"])
    if (
        len(clock) != len(report["frames"])
        or not np.all(np.isfinite(clock))
        or np.any(np.diff(clock) <= 0)
    ):
        raise ValueError("Wrong pose clock")
    frames = np.array(track["frame_times_s"])
    idx = np.searchsorted(frames, clock - 0.0001)
    if np.any(idx >= len(frames)) or np.any(np.abs(frames[idx] - clock) > 0.0001):
        raise ValueError("Unmatched pose timestamps")
    samples = track["samples"]
    bt = np.array([s["time_s"] for s in samples])
    if np.any(np.diff(bt) <= 0):
        raise ValueError("Unordered ball samples")
    result = []
    for t in times:
        slots = defaultdict(list)
        first, last = clock.searchsorted([t - 0.25, t + 0.20])
        for u, frame in zip(clock[first:last], report["frames"][first:last], strict=True):
            for key in ("near", "far"):
                for p in frame[key]:
                    rep = torso(p)
                    if rep:
                        slots[key, p["track_id"]].append((u - t, p, rep))
        i, j = bt.searchsorted([t - 0.12, t + 0.12])
        ball = [(s["time_s"] - t, np.asarray(s["pixel"])) for s in samples[i:j]]
        options = []
        for (key, _), seq in slots.items():
            ev = player_evidence(seq, ball, "near" if key == near_slot else "far")
            if ev:
                options.append(ev)
        options.sort(key=lambda ev: -ev["score"])
        if (
            not options
            or options[0]["score"] < 0.23
            or (len(options) > 1 and options[1]["score"] > 0.80 * options[0]["score"])
        ):
            result.append(None)
        else:
            result.append(options[0])
    return result


def profiles(records):
    votes = defaultdict(Counter)
    for item in records:
        if item and item["hand_vote"]:
            votes[item["track_id"]][item["hand_vote"]] += 1
    result = {}
    for key, counts in votes.items():
        hand, n = counts.most_common(1)[0]
        if n >= 4 and n >= 0.8 * sum(counts.values()):
            result[key] = hand
    return result, votes


def racket_support(ratings, tracking, players):
    """Small optional positive correction. No pose veto, forced timing or handedness prior."""
    if players is None:
        return ratings
    records = evidence(tracking, players, [t for t, _ in ratings])
    result = []
    for (t, p), item in zip(ratings, records, strict=True):
        extra = 0.0
        if item is not None:
            extra = 0.25 * min(1, item["score"] / 0.40) * min(1, item["speed"] / 1.75)
        result.append((t, min(1.0, p + extra)))
    return result


def stroke(item, hand):
    if item is None or hand is None or item["contact_side"] is None:
        return None
    if hand not in ("left", "right"):
        raise ValueError("Unknown racket hand")
    return "forehand" if item["contact_side"] == hand else "backhand"
