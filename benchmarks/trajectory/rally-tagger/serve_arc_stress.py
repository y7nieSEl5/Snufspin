"""Synthetic checks of the serve fit with known impact and no-impact controls."""

import numpy as np

from serve_arc import proposals


def stress(seed, n=300):
    rng = np.random.default_rng(seed)
    for kind, change, curve in [
        ("toss", (0, 0), 0),
        ("smooth", (0, 0), -5),
        ("straight", (0, 4), -5),
        ("wide", (5, 1), -5),
    ]:
        offsets = []
        for _ in range(n):
            t = np.arange(-65, 28) / 60
            z = np.maximum(0, t)
            vx = rng.uniform(-1, 1)
            vy = rng.uniform(-5, -2.5)
            xy = np.c_[
                vx * t + change[0] * z,
                2.7 + vy * t - 4.905 * t * t + change[1] * z + curve * z * z,
            ]
            a = np.c_[t + 1.5, xy + rng.normal(0, 0.045, xy.shape)]
            # Missing samples plus an occlusion centered on the apex.
            a = a[
                (rng.random(len(a)) > 0.15) & (abs(t - vy / 9.81) > rng.uniform(0, 0.2))
            ]
            offsets.extend(q["time"] - 1.5 for q in proposals({"base": a}, []))
        print(
            seed,
            kind,
            n,
            "calls",
            len(offsets),
            "within 100 ms",
            np.sum(abs(np.array(offsets)) <= 0.10) if any(change) else "-",
        )


if __name__ == "__main__":
    stress(724)
    stress(10933)
