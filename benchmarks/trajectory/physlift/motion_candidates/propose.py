"""Label-free local segment banks. No selected track samples or event times are used."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from flight_bank import baseline, motion_points, paths, players, prepare
from lens import Lens

SOURCES = ("wasb", "motion")
MAX_POINTS = 11


def read(path):
    return json.loads(path.read_bytes())


def load(folder):
    data = read(folder / "views.json")
    track = data["views"]["base"][0]
    size = track["camera"]["image_size_px"]
    cal = folder / "cal.json"
    lens = Lens.from_calibration(read(cal), size) if cal.exists() else None
    clock, wasb, scale = prepare(
        track,
        [read(folder / f"{k}.json") for k in ("candidates", "zoom", "peaks")],
        lens,
    )
    with np.load(folder / "pixels.npz") as cache:
        pixels = motion_points(cache, track, lens, clock)
    motion = [
        [(x / scale, y / scale, q) for x, y, q, _ in row if q >= 15]
        for row in pixels.astype(float).tolist()
    ]
    return (
        clock,
        (wasb, motion),
        players(track, data["pose"], scale),
        baseline(track)[0] / scale,
    )


def segments(clock, frames, outgoing):
    """Longest coherent prefix from each endpoint, linked toward contact.

    Emit original observations for identity diagnostics. Fit independently in each
    direction, allowing cuts inside a longer path. No interpolation across sources.
    """
    runs = [
        p if outgoing else p[::-1]
        for p in paths(clock, frames, outgoing)
        if len(p) >= 3
    ]
    if not runs:
        return np.empty((0, 10)), np.empty((0, MAX_POINTS, 3))
    flat = np.array([pt for path in runs for pt in path], float)
    end = np.repeat(np.cumsum(list(map(len, runs))), list(map(len, runs)))
    time = clock[flat[:, 0].astype(int)]
    breaks = np.flatnonzero(abs(np.diff(time)) > 0.070001) + 1
    if len(breaks):
        end = np.minimum(
            end,
            np.r_[breaks, len(time)][
                breaks.searchsorted(np.arange(len(time)), side="right")
            ],
        )
    keep = np.zeros(len(time), bool)
    blocks, evidence = [], []
    for n in range(MAX_POINTS, 2, -1):
        start = np.flatnonzero(~keep & (np.arange(len(end)) + n <= end))
        span = abs(time[start + n - 1] - time[start])
        start = start[(span >= 0.045) & (span <= 0.180001)]
        ix = start[:, None] + np.arange(n)
        xy = flat[ix, 1:3]
        t = time[ix]
        u = t - t.mean(1, keepdims=True)
        v = (u[:, :, None] * xy).sum(1) / (u * u).sum(1)[:, None]
        center = xy.mean(1)
        pos = center + u[:, :1] * v
        residual = np.linalg.norm(
            xy - center[:, None] - u[:, :, None] * v[:, None], axis=2
        )
        travel = np.linalg.norm(xy[:, 0] - xy[:, -1], axis=1)
        # Allow centroid jitter but reject reversals within a supposed single flight.
        back = np.diff(xy, axis=1) * v[:, None] * (1 if outgoing else -1)
        ok = (
            (travel >= 12)
            & (residual.max(1) <= 8)
            & (back.sum(2).min(1) >= -4 * np.linalg.norm(v, axis=1))
        )
        keep[start[ok]] = True
        blocks.append(
            np.column_stack(
                (
                    flat[start, 0],
                    pos,
                    v,
                    (residual**2).mean(1) ** 0.5,
                    abs(t[:, -1] - t[:, 0]),
                    travel,
                    flat[ix, 3].mean(1),
                    np.full(len(start), n),
                )
            )[ok]
        )
        obs = np.full((ok.sum(), MAX_POINTS, 3), -1.0)
        obs[:, :n] = flat[ix[ok], :3]
        evidence.append(obs)
    return np.concatenate(blocks), np.concatenate(evidence)


def bodies(ts, people):
    """One row per person per exposure, with wrist offsets in body heights."""
    pc, groups = people
    rows = []
    for i, t in enumerate(ts):
        j = pc.searchsorted(t)
        j = min(range(max(0, j - 1), min(len(pc), j + 1)), key=lambda a: abs(pc[a] - t))
        if abs(pc[j] - t) <= 0.060:
            for c, h, wrists in groups[j]:
                hands = list(wrists) + [[9.0, 9.0]] * (2 - len(wrists))
                rows.append([i, *c, h, *hands[0], *hands[1]])
    return np.asarray(rows, float).reshape(-1, 8)


def expand(first, last):
    counts = last - first
    row = np.repeat(np.arange(len(first)), counts)
    return row, np.arange(len(row)) + (first - np.cumsum(counts) + counts)[row]


def distance(q, person):
    d = np.linalg.norm(q, axis=1)
    wrist = np.minimum(
        np.linalg.norm(q - person[:, 4:6], axis=1),
        np.linalg.norm(q - person[:, 6:8], axis=1),
    )
    return d, np.minimum(wrist, 2.0), np.minimum(wrist, 0.8 * d + 0.15)


def best(person, quality):
    order = np.lexsort((-quality, person))
    return order[np.r_[True, np.diff(person[order]) != 0]] if len(order) else order


def points(frames, people, motion):
    """Include nearest high-quality same-frame peaks even if linking failed."""
    out = np.zeros((len(people), 5))
    data = np.asarray([p for row in frames for p in row], float).reshape(-1, 3)
    edge = np.r_[0, np.cumsum(list(map(len, frames)))]
    f = people[:, 0].astype(int)
    b, p = expand(edge[f], edge[f + 1])
    q = (data[p, :2] - people[b, 1:3]) / people[b, 3:4]
    d, w, reach = distance(q, people[b])
    mass = np.log1p(data[p, 2] / (15 if motion else 1))
    j = best(b, 0.12 * mass - reach)
    j = j[d[j] < 1.35]
    out[b[j]] = np.column_stack([mass[j], d[j], w[j], abs(q[j, 0]), q[j, 1]])
    return out


def rank(ts, people, legs, outgoing, motion, center):
    """Project at most 90 ms to a query. Keep the winning leg per person/source/side."""
    feat = np.zeros((len(people), 17))
    win = np.full(len(people), -1, int)
    clock = ts[people[:, 0].astype(int)]
    t = ts[legs[:, 0].astype(int)]
    lo, hi = (-0.090001, 0.0) if outgoing else (0.0, 0.090001)
    a, b = expand(clock.searchsorted(t + lo), clock.searchsorted(t + hi, side="right"))
    dt = clock[b] - t[a]
    pos = legs[a, 1:3] + dt[:, None] * legs[a, 3:5]
    h = people[b, 3]
    q = (pos - people[b, 1:3]) / h[:, None]
    d, w, reach = distance(q, people[b])
    ok = d <= 1.35
    a, b, dt, h, pos, q, d, w, reach = [
        x[ok] for x in (a, b, dt, h, pos, q, d, w, reach)
    ]
    v = legs[a, 3:5]
    rms, span, travel, mass, count = legs[a, 5:].T
    mass = np.log1p(mass / (15 if motion else 1))
    quality = (
        5 * span
        + 0.45 * np.log1p(travel / 20)
        + 0.18 * mass
        - rms / 6
        - 7 * abs(dt)
        - 1.5 * reach
    )
    j = best(b, quality)
    xdir = np.sign(pos[:, 0] - center[0])
    values = np.column_stack(
        (
            count,
            abs(dt),
            span,
            rms,
            travel,
            mass,
            d,
            w,
            q[:, 0],
            q[:, 1],
            v[:, 0] / h,
            v[:, 1] / h,
            v[:, 0] * xdir,
            v[:, 1],
            np.linalg.norm(v, axis=1),
            quality,
            h,
        )
    )
    feat[b[j]] = values[j]
    win[b[j]] = a[j]
    return feat, win, np.unique(a)


def interaction(x, y):
    # Both legs use the same person and exposure as their origin.
    good = (x[:, 0] > 0) & (y[:, 0] > 0)
    diff = np.linalg.norm(x[:, 8:10] - y[:, 8:10], axis=1)
    v, w = x[:, 10:12], y[:, 10:12]
    dv = np.linalg.norm(v - w, axis=1)
    cos = (v * w).sum(1) / np.maximum(
        np.linalg.norm(v, axis=1) * np.linalg.norm(w, axis=1), 1e-8
    )
    return (
        np.column_stack(
            (
                good,
                diff,
                diff * x[:, -1],
                dv,
                cos,
                x[:, 1] + y[:, 1],
                np.minimum(x[:, 4], y[:, 4]),
                x[:, 15] + y[:, 15],
            )
        )
        * good[:, None]
    )


def alternate(ts, frames, outgoing):
    """Diagnostic replacement at >=45 fps. Keep both phases and native indices."""
    if np.median(np.diff(ts)) > 1 / 45:
        return segments(ts, frames, outgoing)
    rows, trace = [], []
    for phase in range(2):
        legs, obs = segments(ts[phase::2], frames[phase::2], outgoing)
        legs[:, 0] = legs[:, 0] * 2 + phase
        valid = obs[:, :, 0] >= 0
        obs[valid, 0] = obs[valid, 0] * 2 + phase
        rows.append(legs)
        trace.append(obs)
    return np.concatenate(rows), np.concatenate(trace)


def build(folder, stride=False):
    ts, pools, pose, center = load(folder)
    p = bodies(ts, pose)
    values = {"ts": ts, "frame": p[:, 0].astype(int)}
    for source, frames in zip(SOURCES, pools):
        motion = source == "motion"
        values[source] = points(frames, p, motion)
        for outgoing, suffix in enumerate(("_in", "_out")):
            key = source + suffix
            legs, obs = (alternate if stride else segments)(ts, frames, bool(outgoing))
            values[key], values[key + "_win"], eligible = rank(
                ts, p, legs, outgoing, motion, center
            )
            values[key + "_eligible"] = eligible
            values[key + "_obs"] = obs.astype(np.float32)
    dest = Path("features")
    np.savez_compressed(dest / folder.name, **values)
    return folder.name, len(ts), len(p)


if __name__ == "__main__":
    Path("features").mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        from functools import partial

        fn = partial(build, stride="--alternate" in sys.argv)
        for row in pool.map(
            fn, sorted(p.parent for p in Path("data").glob("*/views.json"))
        ):
            print(*row, flush=True)
