"""Extract alternative ball tracks from overlapping and multi-resolution WASB peaks."""

import argparse
import math

import numpy as np

from adapt_score import camera
from impact_peaks import DEST, SHAPES, read
from motion_support import recover
from reproject import write
from stereo_audit import replace
from track_paths import associate
from tracklet_trial import link, moving_candidates
from wasb_adapt import CHECK, REVIEW, TRAIN, video_row


def proposals(data, minimum=0.08):
    """Index each output plane by its source exposure, independently of window starts."""
    frames = [[] for _ in range(len(data) + 2)]
    i, j, k = np.nonzero(data[..., 2] >= minimum)
    for a, b, point in zip(i, j, data[i, j, k].tolist(), strict=True):
        frames[a + b].append(point)
    return frames


def clusters(raw):
    """Cluster peaks in source pixels. Redundant windows cast correlated votes."""
    groups = []
    for x, y, p in sorted(raw, key=lambda v: -v[2]):
        for g in groups:
            if math.hypot(g[0] - x, g[1] - y) < 8:
                g[3] += p
                g[4] += p * x
                g[5] += p * y
                break
        else:
            groups.append([x, y, p, p, p * x, p * y])
    return [[a / s, b / s, p, s] for _, _, p, s, a, b in groups]


def candidates(raw, threshold):
    weak = []
    strong = []
    for frame in raw:
        options = clusters(frame)
        weak.append([[x, y, p] for x, y, p, s in options])
        strong.append([[x, y, p * (1 + min(s, 4))] for x, y, p, s in options if p >= threshold])
    return strong, weak


def solve(row, raw, threshold=0.5, filter_hot=False):
    times = row["frame_times_s"]
    size = row["camera"]["image_size_px"]
    strong, weak = candidates(raw, threshold)
    if filter_hot:
        strong = moving_candidates(times, strong, size)
    prior = {i: max(points, key=lambda p: p[2])[:2] for i, points in enumerate(strong) if points}
    path = associate(times, strong, prior, size)
    return path, recover(times, path, weak, True)


def variants(row, scales):
    times = row["frame_times_s"]
    size = row["camera"]["image_size_px"]
    for w, frames in scales.items():
        direct, extended = solve(row, frames)
        yield str(w), direct
        yield f"x{w}", extended
    if len(scales) < 2:
        return
    raw = [[p for points in frame for p in points] for frame in zip(*scales.values(), strict=True)]
    path, ext = solve(row, raw)
    yield "all", path
    yield "xall", ext
    filtered, fext = solve(row, raw, filter_hot=True)
    yield "filter", filtered
    yield "xfilt", fext
    strong, weak = candidates(raw, 0.25)
    linked = link(times, moving_candidates(times, strong, size), size)
    yield "link", linked
    yield "xlink", recover(times, linked, weak, True)


def assemble(key, widths, folder):
    _, row = video_row(key)
    lens = camera(key, row)
    scales = {w: proposals(read(DEST / f"{key}-{w}.npz", row)) for w in widths}
    records = []
    for name, path in variants(row, scales):
        fixed = lens.path(path) if lens and lens.d.size else path
        records.append(dict(replace(row, fixed), id=key + "-" + name))
    print(key, [len(r["samples"]) for r in records], flush=True)
    write(folder / f"{key}.jsonl", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=str)
    p.add_argument("keys", nargs="+", choices=REVIEW + TRAIN + CHECK)
    p.add_argument("--widths", nargs="+", type=int, choices=tuple(SHAPES), default=list(SHAPES))
    a = p.parse_args()
    folder = DEST / a.folder
    folder.mkdir(exist_ok=True)
    for k in a.keys:
        assemble(k, a.widths, folder)
