"""Recover small moving balls by validating native-video proposals across short flights."""

import argparse

import numpy as np

from adapt_score import cache_for, camera, raw_path
from impact_motion import read
from impact_peaks import DEST
from motion_support import recover
from reproject import write
from stereo_audit import replace
from track_paths import associate
from wasb_adapt import CHECK, REVIEW, TRAIN, video_row


def evidence(frames, motion, limit=14):
    """Combine a peak's color change with independent heatmap support at the same time."""
    if len(frames) != len(motion):
        raise ValueError("Mismatched frame count")
    values = np.zeros((len(frames), limit, 4), dtype=np.float32)
    for i, (points, frame) in enumerate(zip(frames, motion, strict=True)):
        for n, (x, y, s) in enumerate(frame[:limit].tolist()):
            if s < 12:
                break
            values[i, n, :3] = [x, y, s]
        for x, y, conf in points:
            d2 = (values[i, :, 0] - x) ** 2 + (values[i, :, 1] - y) ** 2
            j = int(np.argmin(d2))
            if d2[j] <= 9**2 and values[i, j, 2] > 0:
                values[i, j, 3] = max(values[i, j, 3], min(conf, 1))
            else:
                k = int(np.argmin(values[i, :, 2] + 150 * values[i, :, 3]))
                if values[i, k, 3] == 0:
                    values[i, k] = [x, y, 0, min(conf, 1)]
    return values


def votes(times, points, span=6):
    """Vote for observed points along a short flight, never add extrapolated locations."""
    t = np.asarray(times)
    out = np.zeros(points.shape[:2], dtype=np.float32)
    score = points[:, :, 2] / 100 + points[:, :, 3]
    # Endpoints define a velocity hypothesis. Require supporting interior measurements.
    for lo in range(0, len(t) - span, 512):
        hi = min(lo + 512, len(t) - span)
        first = points[lo:hi, :, :2]
        last = points[lo + span : hi + span, :, :2]
        d = last[:, None, :, :] - first[:, :, None, :]
        dt = t[lo + span : hi + span] - t[lo:hi]
        ds = (d**2).sum(-1)
        eligible = (score[lo:hi, :, None] > 0) & (score[lo + span : hi + span, None, :] > 0)
        valid = (ds >= (dt[:, None, None] * 140) ** 2) & (ds <= (dt[:, None, None] * 3300) ** 2)
        a, u, v = np.nonzero(eligible & valid & (dt[:, None, None] < 0.16))
        if not len(u):
            continue
        i = a + lo
        origin = first[a, u]
        velocity = d[a, u, v] / dt[a, None]
        tolerance = 3.6 + 0.010 * np.sqrt(ds[a, u, v])
        n = np.zeros(len(i), int)
        confidence = score[i, u] + score[i + span, v]
        supported = (points[i, u, 3] + points[i + span, v, 3]).copy()
        mid = []
        for tick in range(1, span):
            pred = origin + (t[i + tick] - t[i])[:, None] * velocity
            residual = points[i + tick, :, :2] - pred[:, None, :]
            dist = np.sum(residual**2, axis=-1)
            dist[score[i + tick] <= 0] = np.inf
            j = dist.argmin(axis=1)
            ok = dist[np.arange(len(i)), j] <= tolerance**2
            n += ok
            confidence += score[i + tick, j] * ok
            supported += points[i + tick, j, 3] * ok
            mid.append((tick, j, ok))
        accepted = (n >= span - 2) & ((supported >= 1) | (confidence >= (span + 1) * 0.4))
        value = ((n + 2 + confidence + supported) / (span + 1)).astype(np.float32)
        for tick, j, ok in [(0, u, accepted), *mid, (span, v, accepted)]:
            good = ok & accepted
            np.maximum.at(out, (i[good] + tick, j[good]), value[good])
    return out


def proposals(times, frames, motion):
    points = evidence(frames, motion)
    scores = votes(times, points)
    result = [[] for _ in times]
    for i, j in zip(*np.nonzero(scores), strict=True):
        x, y, _, _ = points[i, j].tolist()
        result[i].append([x, y, float(scores[i, j])])
    return result


def variants(row, cache, motion):
    times = row["frame_times_s"]
    frames = cache["blobs"]
    original = raw_path(row, cache)
    ext = recover(times, original, cache["weak"], True)
    size = row["camera"]["image_size_px"]
    if size[0] != 1920:
        raise ValueError("Motion gates calibrated at 1920 px")
    reliable = proposals(times, frames, motion)
    prior = {i: max(ps, key=lambda p: p[2])[:2] for i, ps in enumerate(reliable) if ps}
    path = associate(times, reliable, prior, size)
    yield "transit", path
    yield "fill", ext | path
    yield "support", recover(times, ext, reliable, True)
    options = [a + b for a, b in zip(cache["weak"], frames, strict=True)]
    yield "strict", recover(times, path, options, True)
    merged = [a + [[x, y, p * 10] for x, y, p in b] for a, b in zip(frames, reliable, strict=True)]
    combined = associate(times, merged, original | prior, size)
    yield "merged", recover(times, combined, cache["weak"], True)


def assemble(key, folder):
    _, row = video_row(key)
    lens = camera(key, row)
    records = []
    for name, path in variants(row, cache_for(key), read(row)):
        fixed = lens.path(path) if lens and lens.d.size else path
        records.append(dict(replace(row, fixed), id=key + "-" + name))
    print(key, [len(r["samples"]) for r in records], flush=True)
    write(folder / f"{key}.jsonl", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("keys", nargs="+", choices=REVIEW + TRAIN + CHECK)
    a = p.parse_args()
    folder = DEST / a.folder
    folder.mkdir(exist_ok=True)
    for key in a.keys:
        assemble(key, folder)
