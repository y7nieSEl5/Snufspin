from pathlib import Path

import numpy as np

from .data import read
from .dense import TILE_FLOOR
from .features import RATE, WIDTH, encode_path
from .proposals import link


def pack(cam, t, frames, pose=None, grid=None):
    """Rows are ragged in time. Track identity is the row, independent of detector order."""
    if grid is None:
        grid = np.arange(int(np.floor(t[-1] * RATE)) + 1) / RATE
    chunks = []
    for track in link(t, frames, cam["image_size_px"][0]):
        ix = np.array([i for i, _ in track])
        pts = np.array([p for _, p in track])
        ticks = t[ix]
        start = max(0, round(ticks[0] * RATE) - 1)
        end = min(len(grid), round(ticks[-1] * RATE) + 2)
        local = grid[start:end]
        x = encode_path(
            cam,
            ticks,
            pts[:, :2],
            local,
            pose[ix] if pose is not None else None,
            pts[:, 2],
            pts[:, 3],
        )
        j = np.searchsorted((ticks[1:] + ticks[:-1]) / 2, local)
        # Association truth follows the observation, never the entire linked fragment.
        chunks.append((start, x, pts[j, 4]))
    return grid, chunks


def store(key, grid, chunks, y, known, anchor, **extra):
    assert anchor.shape == (len(grid), WIDTH)
    sizes = np.array([len(x) for _, x, _ in chunks], int)
    starts = np.array([a for a, _, _ in chunks], int)
    np.savez(
        key,
        starts=starts,
        sizes=sizes,
        x=np.concatenate([x for _, x, _ in chunks]).astype("f"),
        active=np.concatenate([a for _, _, a in chunks]).astype(bool),
        y=y,
        known=known,
        anchor=anchor,
        **extra,
    )
    return len(chunks), len(grid), int(sizes.sum())


def detectors(k, r, d):

    n = len(r["frame_times_s"])
    frames = [[] for _ in range(n)]
    lens = None
    if (d / "cal.json").exists():
        from .lens import Lens

        lens = Lens.from_calibration(read(d / "cal.json"), r["camera"]["image_size_px"])
    for src, path in enumerate(
        [
            d / "candidates.json",
            Path(k + ".tile"),
            (d / "zoom.json" if (d / "zoom.json").exists() else Path(k + ".zoom")),
        ]
    ):
        cache = read(path)
        assert cache["video_sha256"] == r["video_sha256"]
        if src == 1 and cache.get("floor") != TILE_FLOOR:
            raise ValueError("Rescan tiled peaks with the required heatmap floor")
        points = cache["blobs"]
        assert len(points) == n
        if lens:
            points, _ = lens.candidates(points, {})
        accepted = 0
        for frame, extra in zip(frames, points):
            for x, y, mass in extra:
                if any((x - a) ** 2 + (y - b) ** 2 <= 49 for a, b, *_ in frame):
                    continue
                frame.append((x, y, mass, src / 3, False))
                accepted += 1
        print(k, path.name, accepted, flush=True)
    return frames
