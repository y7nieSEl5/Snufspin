"""Optional near-baseline toss recovery after competitive hit detection.

Intersect image rays with the vertical plane through the near baseline.
These are approximate toss coordinates. A departing ball leaves that plane,
so model its apparent acceleration with a perspective denominator.
"""

import argparse
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import numpy as np

from contact_timing import MIN_GAP
from lens import Lens
from stroke_motion import torso


def project(track, caches, lens):
    """Use weak full-frame maxima for toss support, including high tosses."""
    clock = np.asarray(track["frame_times_s"])
    if (
        not len(clock)
        or not np.all(np.isfinite(clock))
        or not np.all(np.diff(clock) > 0)
    ):
        raise ValueError("Invalid exposure clock")
    if lens and list(lens.size) != track["camera"]["image_size_px"]:
        raise ValueError("Lens size mismatch")
    pools = []
    for a in caches:
        pool = a["weak"] if "weak" in a else a["blobs"]
        if (
            a["video_sha256"] != track["video_sha256"]
            or len(pool) != len(clock)
            or a.get("different", 0)
        ):
            raise ValueError("Inconsistent WASB cache")
        pools.append(pool)
    if not pools:
        raise ValueError("Missing WASB input")
    c = track["camera"]
    o = np.array(c["position_m"])
    f = np.array(c["focal_px"])
    frames = [[p for view in v for p in view] for v in zip(*pools, strict=True)]
    if lens:
        frames = lens.candidates(frames, {})[0]
    m = np.array(
        [[t, x, y, s] for t, row in zip(clock, frames, strict=True) for x, y, s in row],
        float,
    ).reshape(-1, 4)
    ray = np.column_stack(
        ((m[:, 1:3] - c["principal_px"]) / f, np.ones(len(m)))
    ) @ np.array(c["world_to_camera"])
    plane = 0 if o[0] < 0 else 23.77
    valid = (plane - o[0]) * ray[:, 0] > 0.1
    m = m[valid]
    ray = ray[valid]
    m[:, 1:3] = o[1:] + ray[:, 1:] * (plane - o[0]) / ray[:, 0, None] - [5.485, 0]
    return m[(abs(m[:, 1]) < 7) & (m[:, 2] > 0) & (m[:, 2] < 6)]


def seeds(m):
    """Vote for apices from pairs of measurements on opposite sides of a toss."""
    cells = Counter()
    a = m[(m[:, 2] > 1.9) & (m[:, 2] < 5) & (abs(m[:, 1]) < 5.5)]
    for t, x, y, _ in a:
        lo, hi = np.searchsorted(a[:, 0], [t + 0.35, t + 1.1])
        if hi - lo < 1:
            continue
        u = a[lo:hi, 0] - t
        v = (a[lo:hi, 1:3] - [x, y]) / u[:, None]
        top = u * 0.5 + v[:, 1] / 9.81
        h = y + 4.905 * top**2
        valid = (
            (top > 0.18)
            & (u - top > 0.08)
            & (h >= 2.65)
            & (h <= 4.8)
            & (abs(v[:, 0]) < 1.35)
        )
        for j in np.flatnonzero(valid):
            cells[
                round((t + top[j]) * 10),
                round((x + top[j] * v[j, 0]) * 5),
                round(h[j] * 5),
            ] += 1
    used = []
    for (t, x, h), n in cells.most_common():
        if n < 4:
            break
        top = np.array([t / 10, x / 5, h / 5])
        if not any(np.max(abs(top - r)) < 0.26 for r in used):
            used.append(top)
            yield top


def closest(t, err, tol):
    """Use at most one detection per exposure across all views."""
    j = np.flatnonzero(err < tol)
    order = j[np.argsort(err[j])]
    return order[np.unique(t[order], return_index=True)[1]]


def fit(a, seed):
    """Remove gravity and iteratively narrow the fitted toss column."""
    t, x, h = seed
    u = a[:, 0] - t
    q = a[:, 1:3].copy()
    q[:, 1] += 4.905 * u * u
    d = np.column_stack([np.ones(len(u)), u])
    coef = np.array([[x, h], [0.0, 0.0]])
    for tol in [0.5, 0.25, 0.15, 0.11]:
        err = np.linalg.norm(q - d @ coef, axis=1)
        j = closest(u, err, tol)
        if len(j) < 10 or np.ptp(u[j]) < 0.48:
            return
        coef = np.linalg.lstsq(d[j], q[j], rcond=None)[0]
    (x, h), (vx, vy) = coef
    top = vy / 9.81
    h += 4.905 * top**2
    if abs(top) > 0.12 or abs(vx) > 1.4 or h < 2.65:
        return
    w = u[j] - top
    if (
        w.min() > -0.31
        or w.max() < 0.13
        or np.sum(w < -0.1) < 4
        or np.sum(w > 0.06) < 3
    ):
        return
    if np.ptp(a[j, 2]) < 0.48:
        return
    return t + top, x + top * vx, h, vx


class Strike(NamedTuple):
    support: float
    time: float
    lateral: float
    height: float


def search(m, clock):
    """Fit the outgoing path at actual exposures along the falling branch."""
    trials = []
    for seed in seeds(m):
        lo, hi = np.searchsorted(m[:, 0], seed[0] + np.array([-0.66, 0.46]))
        arc = fit(m[lo:hi], seed)
        if arc is None:
            continue
        top, x, h, vx = arc
        lo, hi = np.searchsorted(m[:, 0], [top - 0.7, top + 1.1])
        a = m[lo:hi]
        u = a[:, 0] - top
        err = np.hypot(a[:, 1] - x - vx * u, a[:, 2] - h + 4.905 * u * u)
        for t in clock[(clock > top + 0.13) & (clock < top + 0.7)]:
            dt = t - top
            y = h - 4.905 * dt * dt
            if not 2.0 < y < 3.4:
                continue
            b = closest(u, np.where(u <= dt, err, np.inf), 0.10)
            if len(b) < 10 or u[b].max() < dt - 0.14:
                continue
            left = np.unique(np.floor(u[b] * 25)).size
            if left < 9:
                continue
            r = a[(u > dt + 0.025) & (u < dt + 0.38) & (a[:, 3] >= 1)]
            if len(r) < 6:
                continue
            v = r[:, 0] - t
            if np.ptp(v) < 0.17 or v.max() < 0.26 or v.min() > 0.14:
                continue
            xy = r[:, 1:3] - [x + vx * dt, y]
            # Rate approximates forward speed divided by initial depth.
            for rate in (2, 5, 8):
                z = v / (1 + rate * v)
                vel = (xy / z[:, None])[v > 0.16]
                residual = xy[:, None, :] - z[:, None, None] * vel
                errors = np.linalg.norm(residual, axis=2)
                j = np.argmax(np.sum(errors < 0.1, axis=0))
                c = closest(v, errors[:, j], 0.1)
                if (
                    len(c) < 6
                    or v[c].min() > 0.14
                    or v[c].max() < 0.26
                    or np.ptp(v[c]) < 0.17
                ):
                    continue
                ns = np.unique(np.floor(v[c] * 25)).size
                if ns < 5:
                    continue
                wx, wy = vel[j]
                if abs(wx) < 1.5 or np.hypot(wx - vx, wy + 9.81 * dt) < 2.5:
                    continue
                quality = (
                    left
                    + ns
                    - 7 * np.mean(errors[c, j]) / 0.1
                    - 4 * np.mean(err[b]) / 0.1
                )
                trials.append(Strike(float(quality), float(t), x + vx * dt, y))
    accepted = []
    for row in sorted(trials, reverse=True):
        if all(abs(row.time - other.time) > 0.6 for other in accepted):
            accepted.append(row)
    return accepted


def raised_hands(track, pose):
    """The dense pose keypoints are already in the virtual pinhole image."""
    plane = 0 if track["camera"]["position_m"][0] < 0 else 23.77
    for t, frame in zip(pose["timestamps_s"], pose["frames"], strict=True):
        for player in frame["near"]:
            if player.get("x_m") is None or abs(player["x_m"] - plane) > 2:
                continue
            body = torso(player)
            if body is None:
                continue
            ctr, height, hands = body
            for w in hands.values():
                if w[1] < -0.25:
                    yield t, ctr + w * height, height


def overhead(track, hands, row):
    """Require the fitted strike within racket reach of a raised wrist."""
    cam = track["camera"]
    o = np.array(cam["position_m"])
    plane = 0 if o[0] < 0 else 23.77
    world = np.array([plane, row.lateral + 5.485, row.height])
    point = np.array(cam["world_to_camera"]) @ (world - o)
    if point[2] <= 0:
        return False
    pixel = cam["principal_px"] + np.array(cam["focal_px"]) * point[:2] / point[2]
    return any(
        abs(row.time - u) <= 0.1 and np.linalg.norm(pixel - hand) < 0.5 * height
        for u, hand, height in hands
    )


def extend(track, previous, caches, pose, lens=None):
    """Add isolated near serves. Preserve previous calls and reconstruction."""
    for source in (previous, pose):
        if any(source[k] != track[k] for k in ("id", "video_sha256")):
            raise ValueError("Mismatched source")
    points = project(track, caches, lens)
    clock = np.array(track["frame_times_s"])
    calls = list(previous["hits_s"])
    if any(not clock[0] - 0.0001 <= t <= clock[-1] + 0.0001 for t in calls) or any(
        a >= b for a, b in pairwise(calls)
    ):
        raise ValueError("Invalid prior hits")
    hands = list(raised_hands(track, pose))
    additions = []
    # A serve starts a new exchange. Do not reinterpret an ongoing rally.
    if hands:
        times = np.unique([u for u, _, _ in hands])
        # Restrict the costly apex search to possible hand-contact windows.
        lo = np.searchsorted(times, points[:, 0] - 0.6)
        hi = np.searchsorted(times, points[:, 0] + 1.6)
        for row in search(points[lo < hi], clock):
            t = row.time
            if any(-MIN_GAP < t - u < 2.5 for u in calls) or not overhead(
                track, hands, row
            ):
                continue
            additions.append(t)
            calls.append(t)
    return dict(previous, hits_s=sorted(calls), near_serve_s=sorted(additions))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "track",
        "previous",
        "candidates",
        "peaks",
        "pose",
        "output",
        "--zoom",
        "--lens",
    ):
        p.add_argument(name, type=Path)
    args = p.parse_args()

    def read(path):
        return json.loads(path.read_text())

    track = read(args.track)
    caches = [read(args.candidates), read(args.peaks)]
    if args.zoom:
        caches.insert(1, read(args.zoom))
    lens = (
        Lens.from_calibration(read(args.lens), track["camera"]["image_size_px"])
        if args.lens
        else None
    )
    result = extend(track, read(args.previous), caches, read(args.pose), lens)
    with args.output.open("x") as out:
        json.dump(result, out, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
