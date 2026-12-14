"""Recover existing WASB peaks supported by short moving tracks in one camera."""

import argparse
import bisect
import json
import math
from pathlib import Path

import numpy as np


def anchors(times, path):
    """Find local high-motion runs. Allow the ball to change direction at a contact."""
    indices = sorted(path)
    if len(indices) < 3:
        return []
    t = np.array([times[i] for i in indices])
    xy = np.array([path[i] for i in indices])
    dt = np.diff(t)
    v = np.diff(xy, axis=0) / dt[:, None]
    residual = np.linalg.norm(
        (v[1:] - v[:-1]) * (dt[1:] * dt[:-1] / (dt[1:] + dt[:-1]))[:, None], axis=1
    )
    speed = np.linalg.norm(xy[2:] - xy[:-2], axis=1) / (dt[1:] + dt[:-1])
    good = (dt[1:] + dt[:-1] <= 0.115) & (speed > 90) & (speed < 3500) & (residual < 6)
    return [indices[j] for j in sorted({i + k for i in np.flatnonzero(good) for k in (0, 1, 2)})]


def recover(times, path, frames, extend=False):
    """Use only original anchors. No synthetic pixels and no recursive extension."""
    if len(times) != len(frames):
        raise ValueError("Mismatched clocks")
    seeds = anchors(times, path)
    result = path.copy()
    if not seeds:
        return result
    protected = set(seeds)
    for i, candidates in enumerate(frames):
        if not candidates or i in protected:
            continue
        j = bisect.bisect_left(seeds, i)
        a = seeds[max(0, j - 3) : j]
        b = seeds[j : j + 3]
        t = times[i]
        estimates = []
        if a and b and times[b[0]] - times[a[-1]] < 0.15:
            lo, hi = a[-1], b[0]
            dt = times[hi] - times[lo]
            if 90 * dt < math.dist(path[lo], path[hi]) < 3500 * dt:
                estimates.append(
                    [
                        x + (y - x) * (t - times[lo]) / dt
                        for x, y in zip(path[lo], path[hi], strict=True)
                    ]
                )
        if extend:
            for group in [a, b]:
                if len(group) != 3 or min(abs(times[h] - t) for h in group) > 0.065:
                    continue
                u, v, w = group
                dt = times[w] - times[u]
                if dt > 0.115 or not 90 * dt < math.dist(path[w], path[u]) < 3500 * dt:
                    continue
                slope = [(y - x) / dt for x, y in zip(path[u], path[w], strict=True)]
                pred = [x + (times[v] - times[u]) * y for x, y in zip(path[u], slope, strict=True)]
                if math.dist(pred, path[v]) < 5:
                    estimates.append(
                        [x + (t - times[u]) * y for x, y in zip(path[u], slope, strict=True)]
                    )
        if not estimates:
            continue
        old = path.get(i)
        best = None
        for x, y, score in candidates:
            err = min(math.dist((x, y), p) for p in estimates)
            if err > 9 or (old is not None and math.dist(old, (x, y)) < 15):
                continue
            rank = err - 1.5 * math.log(min(1.0, score))
            if best is None or rank < best[0]:
                best = rank, [x, y]
        if best is not None:
            result[i] = best[1]
    return result


def apply(row, cache, weak, lens, extend=False):
    """Validate association in native pixels before returning a rectified track."""
    from track_paths import associate

    times = row["frame_times_s"]
    if not row["video_sha256"] or any(
        src["video_sha256"] != row["video_sha256"] for src in (cache, weak)
    ):
        raise ValueError("WASB source mismatch")
    if cache.get("spacing", 1) != 1 or weak.get("different", 0) != 0:
        raise ValueError("Expected the same stride-one candidates")
    if (
        len(times) != len(cache["blobs"])
        or len(times) != len(weak["weak"])
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Invalid clock")
    size = row["camera"]["image_size_px"]
    if size[0] != 1920:
        raise ValueError("Motion gates calibrated at 1920 px width")
    prior = {int(i): p for i, p in cache["selected"].items()}
    path = associate(times, cache["blobs"], prior, size)

    def samples(points):
        if lens.d.size:
            points = lens.path(points)
        return [{"time_s": times[i], "pixel": points[i]} for i in sorted(points)]

    if samples(path) != row["samples"]:
        raise ValueError("Cannot reproduce original track with this cache and lens")
    recovered = recover(times, path, weak["weak"], extend)
    return dict(row, samples=samples(recovered))


if __name__ == "__main__":
    from lens import Lens
    from reproject import write
    from score import read_rows

    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("track", "candidates", "peaks", "calibration", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--extend", action="store_true", help="Experimental one-sided extension")
    args = parser.parse_args()
    (row,) = read_rows(args.track)
    lens = Lens.from_calibration(
        json.loads(args.calibration.read_text()), row["camera"]["image_size_px"]
    )
    updated = apply(
        row,
        json.loads(args.candidates.read_text()),
        json.loads(args.peaks.read_text()),
        lens,
        args.extend,
    )
    write(args.output, [updated])
