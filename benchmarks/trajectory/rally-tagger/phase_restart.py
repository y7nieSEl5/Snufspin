"""Test unanchored, pixel-supported ball tracklets near players during long gaps."""

import numpy as np

from stroke_motion import torso


def restart(track, report, points):
    if any(track[k] != report[k] for k in ("id", "video_sha256")):
        raise ValueError("Wrong player clip")
    clock = np.array(track["frame_times_s"])
    pc = np.array(report["timestamps_s"])
    if len(pc) != len(report["frames"]) or not np.all(np.diff(pc) > 0) or len(points) != len(clock):
        raise ValueError("Different frame clocks")
    if not len(pc):
        return track
    ids = pc.searchsorted(clock)
    left = np.maximum(ids - 1, 0)
    right = np.minimum(ids, len(pc) - 1)
    ids = np.where(abs(pc[left] - clock) < abs(pc[right] - clock), left, right)
    samples = track["samples"]
    ts = np.array([s["time_s"] for s in samples])
    lo = ts.searchsorted(clock - 0.1)
    hi = ts.searchsorted(clock + 0.1)
    # Search on both sides of sparse windows. No hit labels, phase model or proposal times.
    active = (hi - lo < 2) & (abs(clock - pc[ids]) <= 0.025)
    add = {}
    for i in np.flatnonzero(active):
        frame = report["frames"][ids[i]]
        xy = points[i, :, :2]
        keep = np.zeros(len(xy), bool)
        for player in frame["near"] + frame["far"]:
            body = torso(player)
            if body is None:
                continue
            c, h, wrists = body
            for w in wrists.values():
                keep |= np.linalg.norm((xy - c) / h - w, axis=1) < 0.68
        keep &= points[i, :, 2] >= 16
        if not keep.any():
            continue
        for step in (1, -1):
            if not 0 <= i + 4 * step < len(points):
                continue
            a, b = np.where(keep[:, None] & (points[i + step, :, 2][None, :] >= 15))
            prev = xy[a]
            cur = points[i + step, b, :2]
            vel = cur - prev
            speed = np.linalg.norm(vel, axis=1)
            good = (speed >= 3) & (speed <= 50)
            a = a[good]
            b = b[good]
            path = [points[i, a], points[i + step, b]]
            for j in (2, 3, 4):
                if not len(path[-1]):
                    break
                expect = 2 * path[-1][:, :2] - path[-2][:, :2]
                pool = points[i + step * j]
                dist = np.linalg.norm(expect[:, None] - pool[None, :, :2], axis=2)
                dist[:, pool[:, 2] < 13] = np.inf
                ix = dist.argmin(1)
                ok = dist.min(1) < 4.5
                path = [p[ok] for p in path] + [pool[ix[ok]]]
            if not len(path[-1]):
                continue
            for run in np.stack(path, 1):
                length = np.linalg.norm(run[-1, :2] - run[0, :2])
                if length < 17:
                    continue
                # Require image travel and sustained color or brightness.
                if np.median(run[:, 3]) < 16 and np.median(run[:, 2]) < 65:
                    continue
                quality = float(np.median(run[:, 2]) + 0.5 * np.median(run[:, 3]))
                for j, p in enumerate(run):
                    f = i + step * j
                    if f not in add or add[f][0] < quality:
                        add[f] = (quality, p[:2])
    used = set(clock.searchsorted(ts - 0.0001))
    extra = [
        {"time_s": float(clock[i]), "pixel": xy.tolist()}
        for i, (_, xy) in add.items()
        if i not in used
    ]
    return dict(track, samples=sorted(samples + extra, key=lambda r: r["time_s"]))
