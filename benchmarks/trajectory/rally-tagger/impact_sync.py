"""Check the unlabeled October overlap using only visual trajectories."""

import itertools
import json

import numpy as np

from gap_views import rays
from impact_overlap import START, profile, record
from impact_paths import proposals, solve
from impact_peaks import DEST, read
from stereo_audit import checked_external, pixels, positions, replace, sync
from stereo_check import intersect


def block_lag(a, b, start, center):
    """A broad second peak can make a local lag ambiguous despite a good fit."""
    ts, r, c = a
    mask = (ts >= start) & (ts < start + 10)
    if mask.sum() < 18:
        return None

    def score(d):
        _, _, err = intersect((ts[mask], r[mask], c), b, d)
        return np.exp(-0.5 * (err / 0.08) ** 2).sum()

    grid = center + np.arange(-60, 61) / 60
    values = np.asarray([score(x) for x in grid])
    best = int(values.argmax())
    peak = values[best]
    rival = values[abs(grid - grid[best]) > 0.06].max()
    if (
        best in (0, len(values) - 1)
        or peak < 12
        or peak < 3 * np.median(values)
        or peak < 1.25 * rival
    ):
        return None
    return float(max(grid[best] + np.arange(-15, 16) * 0.001, key=score))


def blocks(rows, signals):
    count = stable = accepted = projected = 0
    errors = []
    external = {}
    screened = {}
    t = np.asarray(rows[0]["frame_times_s"])
    for start in range(0, 170, 10):
        u = block_lag(signals[0], signals[1], start, 6.2)
        v = block_lag(signals[0], signals[2], start, 6.8)
        w = block_lag(signals[1], signals[2], start + 6.2, 0.6)
        count += 1
        if None in (u, v, w):
            continue
        stable += 1
        if abs(u + w - v) > 0.020:
            continue
        accepted += 1
        select = (t >= start) & (t < start + 10)
        query = t[select]
        a = positions(intersect(signals[0], signals[1], u), query, True)
        b = positions(intersect(signals[1], signals[2], w), query + u, False)
        left, right = pixels(rows[0], a), pixels(rows[0], b)
        projected += len(right)
        idx = np.flatnonzero(select)
        external.update({int(idx[i]): p for i, p in right.items()})
        passed = checked_external(right, left, query - query[0])
        screened.update({int(idx[i]): p for i, p in passed.items()})
        errors.extend(
            np.linalg.norm(np.array(left[k]) - right[k]) for k in left.keys() & right.keys()
        )
    (DEST / "external-points.json").write_text(
        json.dumps({"video_sha256": rows[0]["video_sha256"], "all": external, "screened": screened})
    )
    return {
        "screened": len(screened),
        "blocks": count,
        "all_lags": stable,
        "closed": accepted,
        "external": projected,
        "shared": len(errors),
        "error_p50_p90": np.percentile(errors, [50, 90]).round(2).tolist() if errors else [],
    }


def overlap():
    signals = []
    rows = []
    for i in START:
        _, row = record(i)
        lens, _ = profile(i, row["camera"]["image_size_px"])
        raw = proposals(read(DEST / f"view{i}-512.npz", row))
        _, path = solve(row, raw)
        row = replace(row, lens.path(path))
        rows.append(row)
        signals.append(rays(row))
    results = {}
    for i, j in itertools.combinations(range(3), 2):
        stats = sync(signals[i], signals[j])
        results[f"{i}-{j}"] = stats
        print(i, j, stats, flush=True)
    u, v, w = (results[k] for k in ("0-1", "0-2", "1-2"))
    error = abs(u["lag"] + w["lag"] - v["lag"])
    results["closure_ms"] = round(1000 * error, 2)
    if all(d["accepted"] for d in (u, v, w)) and error <= 0.020:
        t = np.array(rows[0]["frame_times_s"]) + u["lag"]
        points = intersect(signals[1], signals[2], w["lag"])
        external = positions(points, t, False)
        projected = pixels(
            rows[0],
            {
                i: p
                for i, p in external.items()
                if int((t[i] - u["lag"]) // 30) in set(u["active"]) & set(v["active"])
                and int(t[i] // 30) in w["active"]
            },
        )
        results["projections"] = len(projected)
        print("3-view candidates", len(projected))
    results["local"] = blocks(rows, signals)
    print(results["local"])
    (DEST / "sync.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    overlap()
