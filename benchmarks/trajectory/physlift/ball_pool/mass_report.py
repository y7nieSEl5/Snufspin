"""Audit additions after suppression against existing zoom blobs."""

import csv
from pathlib import Path
from audit import read
from frozen_tiles import GRIDS, batch
from tile_mass import additions


def counts(k, source, floor):
    raw = batch(k) / "raw" / k
    original = read(raw / "zoom.json")["blobs"]
    full = read(raw / "candidates.json")["blobs"]
    suffix = ".fast" if source == "fast" else ".field" if source in GRIDS else ""
    d = read(Path(k + suffix + ".json"))
    mode = "2" if source == "fast" else "1"
    tiles = GRIDS.get(source, range(13, 16))
    peaks, rescored, components = [], [], []
    for i, row in enumerate(original):
        if source == "gap" and full[i]:
            continue
        args = d, str(i), mode, tiles, row
        peaks.extend(additions(*args, floor, raw_scores=True))
        rescored.extend(additions(*args, floor))
        components.extend(additions(*args))
    assert [p[:2] for p in peaks] == [p[:2] for p in rescored]

    def strong(rows):
        return sum(p[2] >= 1 for p in rows)

    return [
        k,
        source,
        floor,
        len(peaks),
        strong(peaks),
        strong(rescored),
        len(components),
        strong(components),
    ]


if __name__ == "__main__":
    with open("mass.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            "clip arm floor peaks peak_strong rescored_strong components component_strong".split()
        )
        for k in ("e1", "d2", "d4", "d1"):
            for source in ("roi", "gap", "two", "three", "field", "fast"):
                writer.writerow(counts(k, source, 0.25 if source == "field" else 0.15))
