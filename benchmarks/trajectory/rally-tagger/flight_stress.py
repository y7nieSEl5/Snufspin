"""Probe the local flight fits without any reviewed data or player information."""

import numpy as np

from contact_flights import serves


def trial(seed, fps, strike):
    rng = np.random.default_rng(seed)
    u = np.arange(-fps, fps // 2) / fps
    h = rng.uniform(2.15, 2.95)
    vx, vy = rng.uniform(-0.8, 0.8), rng.uniform(-4.5, -2)
    wx, wy = rng.uniform(-6, 6), rng.uniform(-4, 4)
    x, y = vx * u, h + vy * u - 4.905 * u**2
    if strike:
        x += (wx - vx) * np.maximum(u, 0)
        y += (wy - vy) * np.maximum(u, 0)
    a = np.column_stack((1 + u, x, y))
    a[:, 1:] += rng.normal(0, 0.04, (len(u), 2))
    keep = (rng.random(len(u)) > 0.1) & (abs(u) > rng.uniform(0, 0.08))
    # Unrelated ball in flight during the same interval.
    other = np.column_stack((1 + u, 2 - 3 * u, 1 - 2 * u - 4.905 * u**2))
    points = np.vstack((a[keep], other))
    return [r.time for r in serves(points[np.argsort(points[:, 0], kind="stable")])]


if __name__ == "__main__":
    for fps in (30, 60):
        for strike in (True, False):
            rows = [trial(seed, fps, strike) for seed in range(100)]
            matches = sum(
                strike and any(abs(u - 1) <= 0.1 for u in row) for row in rows
            )
            print(
                fps,
                "strike" if strike else "drop",
                matches,
                sum(map(len, rows)) - matches,
            )
