"""Experimental WASB tracklet DAG for contact proposals only."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from court_contacts import baseline
from lens import Lens
from reacquire import paths, players, views


@dataclass
class Segment:
    rows: list
    start: float
    end: float
    first: np.ndarray
    last: np.ndarray
    velocity: np.ndarray
    reward: float
    hand: float


def segments(track, frames, pose, period=0.10):
    """Retain competing measured runs from both directions in each time bin."""
    clock = np.asarray(track["frame_times_s"])
    center, scale = baseline(track)
    hands = players(track, pose)
    bins = [{} for _ in range(int(clock[-1] / period) + 1)]
    for backward in (False, True):
        for path in paths(clock, frames, backward):
            if len(path) < 4 or max(p[3] for p in path) < 0.25:
                continue
            chunks = {}
            for row in path:
                chunks.setdefault(int(clock[row[0]] / period), []).append(row)
            for b, rows in chunks.items():
                key = tuple(row[:3] for row in rows)
                if len(rows) < 2 or key in bins[b]:
                    continue
                a = np.asarray(rows)
                ts = clock[a[:, 0].astype(int)]
                xy = (a[:, 1:3] - center) / scale
                dt = ts[-1] - ts[0]
                vel = (xy[-1] - xy[0]) / dt
                speed = float(np.linalg.norm(vel))
                if speed < 0.9:
                    continue
                err = np.linalg.norm(xy - xy[0] - (ts - ts[0])[:, None] * vel, axis=1)
                hand = max(
                    (
                        (0.25 + v) * math.exp(-2 * (math.dist((x, y), u) / h) ** 2)
                        for i, x, y, _ in rows
                        for u, h, v in hands[i]
                    ),
                    default=0.0,
                )
                support = min(1, (dt + 1 / 60) / period)
                reward = (
                    support
                    + 0.6 * min(speed / 8, 1)
                    + 0.45 * np.minimum(1, a[:, 3]).mean()
                    - min(1.2, 4 * err.mean())
                    - 0.055 * abs(xy[0, 0])
                )
                bins[b][key] = Segment(rows, ts[0], ts[-1], xy[0], xy[-1], vel, reward, hand)
    return [list(group.values()) for group in bins]


def transition(a, b, mode):
    """Compare a smooth continuation with impulses at an inferred join time.

    Units are apparent meters at the far baseline, y down. The gravity term
    is a soft image-space prior. No inferred points enter the output.
    """
    dt = b.start - a.end
    if not 0 < dt <= 0.25:
        return math.inf, "gap"
    gap = b.first - a.last
    v, w = a.velocity, b.velocity
    if mode == "graph":
        miss = min(math.hypot(*(gap - dt * v)), math.hypot(*(gap - dt * w)))
        return 2.5 * dt + 2 * miss + min(0.8, math.hypot(*(v - w)) / 25), "link"

    gravity = np.array([0.0, 9.81])
    delta = w - v - gravity * dt
    error = gap - dt * v - 0.5 * gravity * dt**2
    # Given the velocity impulse, solve for time remaining after impact.
    after = min(dt, max(0.0, float(error @ delta) / max(float(delta @ delta), 1e-6)))
    residual = math.hypot(*(error - after * delta))
    join = a.last + (dt - after) * v + 0.5 * gravity * (dt - after) ** 2
    mismatch = math.hypot(*delta)
    costs = {"flight": 2.5 * math.hypot(*error) + mismatch / 13}
    if v[1] > 0 and w[1] < 0 and v[0] * w[0] >= 0 and join[1] > -0.6:
        costs["bounce"] = (
            0.35 + 2.5 * residual + abs(delta[0]) / 14 + abs(w[1] + 0.75 * v[1]) / 18
        )
    arm = max(a.hand, b.hand) if mode == "player" else 0.0
    costs["hit"] = 1.12 + 2.5 * residual - 0.70 * arm + max(0.0, 4 - mismatch) / 5
    event = min(costs, key=costs.get)
    return 2.5 * dt + costs[event], event


def decode(bins, mode):
    """Shortest path through the layered DAG, with skips and independent restarts."""
    if mode not in ("graph", "physics", "player"):
        raise ValueError(mode)
    # Entry = cumulative cost, previous entry, segment and incoming transition.
    best = (0.0, None, None, None)
    active = []
    for group in bins:
        if not group:
            continue
        start = min(s.start for s in group)
        active = [e for e in active if start - e[2].end <= 0.25]
        current = []
        for seg in group:
            value, previous, event = best[0] + 1.65, best, "start"
            for e in active:
                cost, state = transition(e[2], seg, mode)
                if e[0] + cost < value:
                    value, previous, event = e[0] + cost, e, state
            current.append((value - seg.reward, previous, seg, event))
        active.extend(current)
        best = min([best, *current], key=lambda e: e[0])
    out = []
    while best[2] is not None:
        out.append((best[2], best[3]))
        best = best[1]
    return out[::-1]


def build(track, ordinary, weak, zoom, pose=None, lens=None):
    """Return unmodified controls plus graph and interaction tracks."""
    control = views(track, ordinary, weak, zoom, pose, lens)
    frames = [
        a + b + c
        for a, b, c in zip(ordinary["blobs"], weak["weak"], zoom["blobs"], strict=True)
    ]
    if lens:
        frames = lens.candidates(frames, {})[0]
    bins = segments(track, frames, pose)
    result = {name: control[name] for name in ("both", "motion")}
    for mode in ("graph", "physics", "player"):
        samples = [
            dict(time_s=track["frame_times_s"][i], pixel=[x, y])
            for seg, _ in decode(bins, mode)
            for i, x, y, _ in seg.rows
        ]
        result[mode] = dict(track, samples=samples)
    return result


def read(path):
    return json.loads(path.read_text())


def run(folder, output):
    track = read(folder / "tr.json")
    cal = folder / "cal.json"
    lens = (
        Lens.from_calibration(read(cal), track["camera"]["image_size_px"])
        if cal.exists()
        else None
    )
    paths_by_mode = build(
        track,
        *[read(folder / (n + ".json")) for n in ("candidates", "peaks", "zoom", "pose")],
        lens,
    )
    if track["id"] != folder.name:
        raise ValueError("Unexpected clip")
    with output.open("w") as stream:
        for mode, row in paths_by_mode.items():
            print(
                json.dumps(dict(row, id=mode + "-" + track["id"]), allow_nan=False), file=stream
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.folder, args.output)
