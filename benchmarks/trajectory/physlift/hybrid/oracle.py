"""Hold the original review-517 detector inputs fixed for the slot eviction comparison."""

from collections import Counter

import numpy as np

from data import reviewed
from features import RATE
from proposals import K, link
from tracks import pack


def audit(cam, t, frames, out):
    clock = t - t[0]
    grid, chunks = pack(cam, clock, frames)
    tracks = link(clock, frames, cam["image_size_px"][0])
    represented = set()
    for track, (start, x, truth) in zip(tracks, chunks, strict=True):
        times = clock[[i for i, _ in track]]
        ids = np.searchsorted((times[1:] + times[:-1]) / 2, grid[start : start + len(x)])
        for tick in np.flatnonzero(truth):
            i, point = track[ids[tick]]
            assert point[-1]
            if abs(clock[i] - grid[start + tick]) > 1 / RATE:
                continue
            represented.add(i)
    counts.update(
        observed=sum(any(p[-1] for p in f) for f in frames),
        original=int((out["identity"] != K).sum()),
        uncapped=len(represented),
    )


if __name__ == "__main__":
    counts = Counter()
    reviewed(audit)
    assert counts["observed"] == 142 and counts["original"] == 73
    print(counts)
