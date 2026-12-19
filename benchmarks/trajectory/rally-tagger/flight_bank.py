"""Select contacts from competing local flights, including clips with no prior hits.

Distances are virtual pixels at 1920 width unless divided by player height
or by the local far-baseline scale. Output positions use the supplied
virtual camera. A fitted contact is never inserted into track samples.
"""

import argparse
import json
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from contact_timing import MIN_GAP
from court_contacts import baseline
from lens import Lens
from reacquire import paths
from stroke_motion import torso


@dataclass
class Leg:
    ids: np.ndarray
    xy: np.ndarray
    strong: np.ndarray
    time: float
    point: np.ndarray
    velocity: np.ndarray
    rms: float

    def at(self, t):
        return self.point + (t - self.time) * self.velocity


def norm(v):
    return float(np.hypot(*v))


def prepare(track, caches, lens):
    clock = np.array(track["frame_times_s"])
    if (
        clock.ndim != 1
        or len(clock) < 2
        or not np.isfinite(clock).all()
        or np.any(np.diff(clock) <= 0)
    ):
        raise ValueError("Invalid exposure clock")
    if lens is not None and list(lens.size) != track["camera"]["image_size_px"]:
        raise ValueError("Mismatched lens")
    pools = []
    for cache in caches:
        rows = cache["weak"] if "weak" in cache else cache["blobs"]
        if (
            cache["video_sha256"] != track["video_sha256"]
            or len(rows) != len(clock)
            or cache.get("different", 0)
        ):
            raise ValueError("Mismatched WASB cache")
        pools.append(rows)
    if not pools:
        raise ValueError("Missing candidates")
    frames = [[p for row in group for p in row] for group in zip(*pools, strict=True)]
    if lens:
        frames = lens.candidates(frames, {})[0]
    scale = track["camera"]["image_size_px"][0] / 1920
    return (
        clock,
        [[[x / scale, y / scale, s] for x, y, s in row] for row in frames],
        scale,
    )


def line(t, xy):
    u = t - t.mean()
    v = (u @ xy) / (u @ u)
    pos = xy.mean(0)
    err = np.linalg.norm(xy - pos - u[:, None] * v, axis=1)
    return pos + u[0] * v, v, err


def runs(clock, frames):
    # Separate seed pools so clutter cannot consume the strong anchors.
    strong = [[p for p in row if p[2] >= 1] for row in frames]
    for source in (strong, frames):
        for backward in (False, True):
            for path in paths(clock, source, backward):
                if len(path) < 4:
                    continue
                a = np.array(path)
                if (
                    np.max(a[:, 3]) < 1
                    or np.linalg.norm(np.ptp(a[:, 1:3], axis=0)) < 25
                ):
                    continue
                yield a


def legs(clock, frames):
    """Build outgoing and incoming segments, each indexed from the contact end."""
    # Endpoints include the two sides of a turn within a continuous path.
    banks = [{}, {}]
    for a in runs(clock, frames):
        for sign, bank in zip((1, -1), banks, strict=True):
            q = a[::sign]
            times = clock[q[:, 0].astype(int)]
            for i in range(len(q) - 3):
                z = q[i : i + 20]
                dt = (times[i : i + 20] - times[i]) * sign
                n = int(dt.searchsorted(0.235))
                if n < 4 or dt[n - 1] < 0.085:
                    continue
                xy = z[:n, 1:3]
                if norm(xy[-1] - xy[0]) < 22:
                    continue
                if i > 0:
                    # Avoid a cut mid-flight unless motion changes abruptly.
                    gap = sign * (times[i] - times[i - 1])
                    prev = q[i - 1, 1:3]
                    if (
                        gap < 0.075
                        and norm(prev - xy[0] + (xy[-1] - xy[0]) * gap / dt[n - 1]) < 10
                    ):
                        continue
                if z[:n, 3].max() < 1:
                    continue
                key = (
                    int(z[0, 0]),
                    round(xy[0, 0] / 8),
                    round(xy[0, 1] / 8),
                    round(xy[-1, 0] / 15),
                    round(xy[-1, 1] / 15),
                )
                pos, v, err = line(dt[:n], xy)
                if np.max(err) > 16:
                    good = err < 12
                    if not good[0] or sum(good) < 4 or max(dt[:n][good]) < 0.085:
                        continue
                    z = z[:n][good]
                    dt = dt[:n][good]
                    n = len(z)
                    xy = z[:, 1:3]
                    pos, v, err = line(dt, xy)
                rms = float(np.mean(err**2) ** 0.5)
                if rms > 8 or norm(v) < 110 or norm(v) > 3200:
                    continue
                leg = Leg(
                    z[:n, 0].astype(int),
                    xy,
                    z[:n, 3] >= 1,
                    times[i],
                    pos,
                    v * sign,
                    rms,
                )
                old = bank.get(key)
                if old is None or len(old.ids) - old.rms < len(leg.ids) - rms:
                    bank[key] = leg
    return [sorted(b.values(), key=lambda a: a.time) for b in banks]


def players(track, pose, scale):
    if any(track[k] != pose[k] for k in ("id", "video_sha256")):
        raise ValueError("Wrong pose")
    clock = np.array(pose["timestamps_s"])
    if clock.ndim != 1 or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0):
        raise ValueError("Invalid pose clock")
    if len(clock) != len(pose["frames"]):
        raise ValueError("Invalid pose length")
    persons = []
    for f in pose["frames"]:
        row = []
        for side in ("near", "far"):
            for p in f.get(side, []):
                if p.get("y_m") is not None and not -1.5 <= p["y_m"] <= 12.47:
                    continue
                body = torso(p)
                if body is None:
                    continue
                center, h, wrists = body
                row.append((center / scale, h / scale, list(wrists.values())))
        persons.append(row)
    return clock, persons


def reach(people, t, pt):
    ts, rows = people
    lo, hi = ts.searchsorted([t - 0.10, t + 0.10])
    choices = []
    for i in range(lo, hi):
        for c, h, hands in rows[i]:
            q = (pt - c) / h
            wrist = min([norm(q - w) for w in hands] + [2.0])
            choices.append(
                (
                    min(wrist, norm(q) * 0.8 + 0.15) + abs(ts[i] - t),
                    norm(q),
                    h,
                    q,
                )
            )
    return min(choices, key=lambda x: x[0], default=(9.0, 9.0, 0.0, [0, 0]))


def turns(outgoing, incoming, people):
    ts = np.array([b.time for b in outgoing])
    for a in incoming:
        lo, hi = ts.searchsorted([a.time - 0.065, a.time + 0.27])
        for b in outgoing[lo:hi]:
            v, w = a.velocity, b.velocity
            dv = v - w
            if norm(dv) < 240:
                continue
            # Closest approach of the two local lines in the same exposure.
            dt = float((b.at(a.time) - a.point) @ dv / (dv @ dv))
            t = float(a.time + dt)
            if not -0.05 <= dt <= 0.16 or not -0.05 <= b.time - t <= 0.16:
                continue
            err = norm(a.at(t) - b.at(t))
            if err > 16:
                continue
            pos = (a.at(t) + b.at(t)) / 2
            r = reach(people, t, pos)
            yield t, a, b, err, pos, r


@dataclass
class Proposal:
    time: float
    quality: float
    kind: str
    point: np.ndarray
    before: list
    after: list

    def record(self, scale):
        def coords(rows):
            return [[i, x * scale, y * scale, s] for i, x, y, s in sorted(rows)]

        return {
            "time_s": self.time,
            "kind": self.kind,
            "pixel": (self.point * scale).tolist(),
            "incoming": coords(self.before),
            "outgoing": coords(self.after),
        }


def source(s):
    return "strong" if s >= 1 else "weak" if s > 0 else "motion"


def observations(leg):
    return [
        [int(i), x, y, "strong" if strong else "weak"]
        for i, (x, y), strong in zip(leg.ids, leg.xy, leg.strong, strict=True)
    ]


def continues(clock, frames, leg, t):
    """Two later detections on the unturned line suggest a pass or crossing."""
    i, j = clock.searchsorted([t + 0.05, t + 0.16])
    hits = 0
    for k in range(i, j):
        x, y = leg.at(clock[k])
        if any(np.hypot(x - u, y - v) < 12 and s >= 1 for u, v, s in frames[k]):
            hits += 1
    return hits >= 2


def reversals(clock, frames, outgoing, incoming, people):
    """Require both sides to have support independent of the contact window."""
    for t, a, b, err, p, (cost, c, _, q) in turns(outgoing, incoming, people):
        vx = a.velocity[0]
        wx, wy = b.velocity
        if cost > 0.48 or c > 1.1 or q[1] > 0.15:
            continue
        if vx * wx >= 0 or abs(vx - wx) < 400:
            continue
        # A rising, fast exit or a high contact with a clear downward exit.
        if not (norm(b.velocity) > 350 and wy < 0 or q[1] < -0.35 and wy > 100):
            continue
        left = [r for r in observations(a) if clock[r[0]] < t]
        right = [r for r in observations(b) if clock[r[0]] > t]
        if any(
            len(side) < 7 or sum(s == "strong" for *_, s in side) < 4
            for side in (left, right)
        ):
            continue
        if continues(clock, frames, a, t):
            continue
        quality = (len(left) + len(right)) / (1 + cost + err / 20)
        i = int(np.argmin(abs(clock - t)))
        yield Proposal(float(clock[i]), quality, "reversal", p, left, right)


def fan(clock, frames, scale, people, incoming, center, pixels):
    """Search outgoing rays with first-order perspective shortening after a gap."""
    for a in incoming:
        vx = a.velocity[0]
        # A fast measured approach must stop near the player. Look back from
        # the receding side even if the post-contact WASB track is empty.
        if abs(vx) < 250 or sum(a.strong) < 5 or a.rms > 6:
            continue
        if vx * (a.point[0] - center[0]) < 0:
            continue
        i, j = clock.searchsorted([a.time + 0.01, a.time + 0.42])
        if j - i < 4:
            continue
        candidates = []
        continuation = 0
        for f in range(i, j):
            x, y = a.at(clock[f])
            if 0.035 < clock[f] - a.time < 0.155 and any(
                np.hypot(x - u, y - v) < 18 for u, v, _ in frames[f]
            ):
                continuation += 1
            candidates.extend((clock[f], u, v, s) for u, v, s in frames[f])
            if pixels is not None:
                candidates.extend(
                    (clock[f], x / scale, y / scale, 0)
                    for x, y, p, _ in pixels[f]
                    if p >= 15
                )
        if continuation >= 2 or len(candidates) < 5:
            continue
        pts = np.array(candidates)
        for t in clock[slice(*clock.searchsorted([a.time, a.time + 0.151]))]:
            p = a.at(t)
            cost, c, h, q = reach(people, t, p)
            if cost > 0.56 or h < 110 or c > 1.1 or q[1] > 0.2 or abs(vx) / h < 1.4:
                continue
            u = pts[:, 0] - t
            xy = pts[:, 1:3] - p
            ok = (
                (u > 0.02)
                & (u <= 0.29)
                & (xy[:, 0] * np.sign(vx) < -20)
                & (xy[:, 1] < 16)
            )
            if ok.sum() < 5:
                continue
            for quality, pts_out in departures(t, p, pts[ok]):
                yield Proposal(
                    float(t),
                    quality / (1 + cost),
                    "departure",
                    p,
                    observations(a),
                    [
                        [int(clock.searchsorted(u)), x, y, source(s)]
                        for u, x, y, s in pts_out
                    ],
                )


def departures(t, p, pts):
    """Vote once per exposure for a receding trajectory through the contact.

    For constant 3D velocity, projected displacement is proportional to
    dt / (1 + rate * dt), where rate is depth velocity divided by initial
    depth. Each late observation proposes an initial image velocity.
    """
    dt = pts[:, 0] - t
    z = pts[:, 1:3] - p
    mass = pts[:, 3]
    for rate in (0, 3, 6):
        offset = dt / (1 + rate * dt)
        velocity = z / offset[:, None]
        anchors = (
            (dt >= 0.10)
            & (abs(velocity[:, 0]) > 300)
            & (np.linalg.norm(velocity, axis=1) < 3500)
        )
        if not anchors.any():
            continue
        v = velocity[anchors]
        residual = z[:, None, :] - offset[:, None, None] * v
        errors = np.sum(residual**2, axis=2)
        labels, inv = np.unique(dt, return_inverse=True)
        score = np.zeros((len(labels), len(v)))
        np.maximum.at(score, inv, np.maximum(0, 1 - errors / 15**2))
        best = score.sum(0).argmax()
        idx = np.where(errors[:, best] < 15**2)[0]
        support = np.unique(dt[idx])
        if len(support) < 5 or np.ptp(support) < 0.07:
            continue

        quality = float(score[:, best].sum())
        if quality < 4 or not np.any(mass[idx] > 0):
            continue
        # Keep one measurement per exposure. A weak component and
        # the brightness peak it explains are not two observations.
        nearest = idx[np.lexsort((errors[idx, best], mass[idx] == 0))]
        chosen = nearest[np.unique(dt[nearest], return_index=True)[1]]
        pts_out = pts[chosen]
        if np.ptp(pts_out[:, 1]) < 65:
            continue
        yield quality, pts_out


def tosses(clock, frames, center, m, out):
    """Search back from a far departure for a gravity-consistent toss column.

    m approximates pixels per metre at the far baseline. lag is the time
    from the apex to contact. Missing samples at contact are allowed.
    """
    for b in out:
        vx, vy = b.velocity
        if (
            abs(vx) < 5 * m
            or abs(vy) > abs(vx) * 0.55
            or b.rms > 0.18 * m
            or len(b.ids) < 6
            or sum(b.strong) < 2
        ):
            continue
        if (
            abs(b.point[0] - center[0]) > 9 * m
            or not 1.6 * m < center[1] - b.point[1] < 4 * m
        ):
            continue
        # Allow short occlusions around contact. Require a compact column of
        # descending observations near the projected server.
        ix, j = clock.searchsorted([b.time - 0.85, b.time])
        pool = np.array(
            [
                (i, x, y, w)
                for i in range(ix, j)
                for x, y, w in frames[i]
                if 1.7 * m < center[1] - y < 5.5 * m
                and abs(x - b.point[0]) < 0.17 * abs(vx) + m
            ]
        )
        if len(pool) < 5:
            continue
        times = clock[pool[:, 0].astype(int)]
        for t in clock[clock.searchsorted(b.time - 0.16) : j + 1]:
            x, y = b.at(t)
            if abs(x - center[0]) > 5.5 * m or not 2.25 * m < center[1] - y < 3.5 * m:
                continue
            dt = t - times
            # arc y(t-d) relative to projected impact, with small transfer error
            near = (abs(pool[:, 1] - x) < 0.28 * m) & (dt > 0.03) & (dt < 0.62)
            if near.sum() < 5:
                continue
            for lag in (0.2, 0.3, 0.4, 0.5):
                e = np.hypot(
                    (pool[:, 1] - x) / m,
                    (pool[:, 2] - y) / m + 9.81 * dt * (lag - 0.5 * dt),
                )
                good = near & (e < 0.45)
                idx = np.flatnonzero(good)
                if idx.size < 5:
                    continue
                idx = idx[np.argsort(e[idx])]
                idx = idx[np.unique(times[idx], return_index=True)[1]]
                if len(idx) < 5 or sum(pool[idx, 3] >= 1) < 3:
                    continue
                d = dt[idx]
                h = pool[idx, 2] / m
                if np.ptp(d) < 0.18 or min(d) > 0.18 or max(d) < 0.27:
                    continue
                if h[-1] - min(h) < 0.38 or h[-1] - np.median(h[:2]) < 0.25:
                    continue
                yield Proposal(
                    float(t),
                    float(np.sum(1 - e[idx]) + sum(b.strong)),
                    "toss",
                    np.array([x, y]),
                    [[int(i), u, v, source(w)] for i, u, v, w in pool[idx]],
                    observations(b),
                )


def outside(samples, t, people, center, m, scale):
    """Reject a coherent outward flight beyond the far sideline, away from players.

    Use the baseline only as a local image scale. A large horizontal offset
    alone is normal on a near return, particularly on off-axis cameras.
    """
    row = np.array(
        [
            [s["time_s"], *(np.asarray(s["pixel"]) / scale)]
            for s in samples
            if -0.015 <= s["time_s"] - t <= 0.27
        ]
    )
    if len(row) < 6 or row[0, 0] > t + 0.07 or np.ptp(row[:, 0]) < 0.15:
        return None
    p, v, err = line(row[:, 0], row[:, 1:])
    p += v * (t - row[0, 0])
    x, y = (p - center) / m
    if not (
        abs(x) > 8
        and -4 < y < 0.5
        and x * v[0] > 0
        and abs(v[0]) > 2 * m
        and max(err) < 8
    ):
        return None
    ts, rows = people
    if sum(bool(r) for r in rows[slice(*ts.searchsorted([t - 0.1, t + 0.1]))]) < 3:
        return None
    cost, dist, *_ = reach(people, t, p)
    if cost < 0.8 or dist < 1.1:
        return None
    return {
        "time_s": t,
        "kind": "outward",
        "pixel": (p * scale).tolist(),
        "samples": len(row),
        "distance_heights": dist,
    }


def motion_points(pixels, track, lens, clock):
    if pixels is None:
        return None
    data = pixels["points"]
    times = pixels["times"]
    if (
        str(pixels["video_sha256"]) != track["video_sha256"]
        or times.shape != clock.shape
        or not np.allclose(times, clock, rtol=0, atol=0.0001)
        or data.ndim != 3
        or data.shape[0] != len(clock)
        or data.shape[-1] != 4
        or not np.isfinite(data).all()
        or (
            lens is not None and not np.allclose(lens.k.diagonal()[:2], pixels["focal"])
        )
    ):
        raise ValueError("Mismatched motion cache")
    return data


def detect(track, previous, caches, pose, lens=None, pixels=None):
    """Choose contacts locally. No call is needed to seed the next flight."""
    clock, frames, scale = prepare(track, caches, lens)
    people = players(track, pose, scale)
    motion = motion_points(pixels, track, lens, clock)
    if any(previous[k] != track[k] for k in ("id", "video_sha256")):
        raise ValueError("Wrong prior")
    old = previous["hits_s"]
    if any(not clock[0] - 0.0001 <= t <= clock[-1] + 0.0001 for t in old) or any(
        x >= y for x, y in pairwise(old)
    ):
        raise ValueError("Invalid prior times")
    sample_clock = np.asarray([s["time_s"] for s in track["samples"]])
    if not np.isfinite(sample_clock).all() or np.any(np.diff(sample_clock) <= 0):
        raise ValueError("Invalid sample clock")
    center, m = baseline(track)
    center /= scale
    m /= scale
    outgoing, incoming = legs(clock, frames)
    options = list(reversals(clock, frames, outgoing, incoming, people))
    options.extend(fan(clock, frames, scale, people, incoming, center, motion))
    options.extend(tosses(clock, frames, center, m, outgoing))
    dropped = []
    calls = []
    for t in old:
        lo, hi = sample_clock.searchsorted([t - 0.02, t + 0.28])
        reason = outside(track["samples"][lo:hi], t, people, center, m, scale)
        if reason and not any(abs(p.time - t) < 0.15 for p in options):
            dropped.append(reason)
        else:
            calls.append(t)
    added = []
    # Resolve return evidence before testing the toss preparation window.
    for p in sorted(options, key=lambda p: (p.kind == "toss", -p.quality)):
        if any(abs(p.time - t) < MIN_GAP for t in calls):
            continue
        # A far toss needs a clear preparation interval. A busy rally
        # can put an unrelated ball in the same narrow column.
        if p.kind == "toss" and any(0 < p.time - t < 2.5 for t in calls):
            continue

        calls.append(p.time)
        added.append(p.record(scale))
    return dict(
        previous,
        hits_s=sorted(calls),
        flight_additions=sorted(added, key=lambda r: r["time_s"]),
        flight_rejections=dropped,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "track",
        "previous",
        "candidates",
        "peaks",
        "pose",
        "output",
        "--zoom",
        "--lens",
        "--pixels",
    ):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()

    def read(path):
        return json.loads(path.read_text())

    track = read(args.track)
    caches = [read(p) for p in (args.candidates, args.zoom, args.peaks) if p]
    lens = (
        Lens.from_calibration(read(args.lens), track["camera"]["image_size_px"])
        if args.lens
        else None
    )
    pixels = None
    if args.pixels:
        with np.load(args.pixels) as data:
            pixels = dict(data)
    result = detect(track, read(args.previous), caches, read(args.pose), lens, pixels)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
