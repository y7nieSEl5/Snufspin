"""Independent measured ball paths for offline hit proposals."""

import math

import numpy as np

from court_contacts import baseline
from court_paths import link
from stroke_motion import torso


def players(track, pose):
    """Return wrist coordinates, size and torso-relative speed for each exposure."""
    ts = np.asarray(track["frame_times_s"])
    if pose is None:
        return [[] for _ in ts]
    if any(track[k] != pose[k] for k in ("id", "video_sha256")):
        raise ValueError("Different player clip")
    times = np.asarray(pose["timestamps_s"])
    if len(times) != len(pose["frames"]) or not np.all(np.diff(times) > 0):
        raise ValueError("Invalid player clock")
    if not len(times):
        return [[] for _ in ts]
    rows = []
    previous = {}
    for t, frame in zip(times, pose["frames"]):
        row = []
        current = {}
        for side in ("near", "far"):
            for p in frame[side]:
                person = torso(p)
                if person is None:
                    continue
                c, h, wrists = person
                for hand, wrist in wrists.items():
                    key = side, p.get("track_id"), hand
                    choices = previous.get(key, [])
                    speed = 0.0
                    if choices:
                        dist, before, last = min(
                            ((math.dist(c, u), w, s) for u, w, s in choices),
                            key=lambda x: x[0],
                        )
                        if dist < 0.4 * h and t - last < 0.1:
                            speed = min(1.0, math.dist(wrist, before) / (t - last) / 6)
                    row.append((c + wrist * h, h, speed))
                    current.setdefault(key, []).append((c, wrist, t))
        rows.append(row)
        previous = current
    j = times.searchsorted(ts)
    a, b = (j - 1).clip(min=0), j.clip(max=len(times) - 1)
    take = np.where(abs(times[a] - ts) <= abs(times[b] - ts), a, b)
    return [rows[i] if abs(times[i] - t) <= 0.04 else [] for i, t in zip(take, ts)]


def paths(clock, frames, backward):
    """Seed on either side of an outage, independent of the original association."""
    if not backward:
        yield from link(clock, frames)
        return
    n = len(clock)
    for path in link(-clock[::-1], frames[::-1]):
        yield [(n - 1 - i, x, y, s) for i, x, y, s in reversed(path)]


def views(track, ordinary, weak, zoom=None, pose=None, lens=None):
    """Competing paths, never interpolation. Preserve the reconstruction input."""
    ts = np.asarray(track["frame_times_s"])
    if not len(ts) or not np.all(np.diff(ts) > 0):
        raise ValueError("Invalid exposure clock")
    for cache in (ordinary, weak, zoom):
        if cache is not None and cache["video_sha256"] != track["video_sha256"]:
            raise ValueError("Different detector clip")
    if weak["different"]:
        raise ValueError("Inconsistent peak cache")
    pools = [ordinary["blobs"], weak["weak"]]
    if zoom is not None:
        pools.append(zoom["blobs"])
    if any(len(p) != len(ts) for p in pools):
        raise ValueError("Different detector clock")
    frames = [sum(row, []) for row in zip(*pools)]
    if lens is not None:
        if list(lens.size) != track["camera"]["image_size_px"]:
            raise ValueError("Different lens size")
        frames = lens.candidates(frames, {})[0]
    center, scale = baseline(track)
    hands = players(track, pose)
    best = {name: {} for name in ("forward", "reverse", "both", "motion")}
    for backward in (False, True):
        direction = "reverse" if backward else "forward"
        for path in paths(ts, frames, backward):
            if len(path) < 4:
                continue
            a = np.asarray(path)
            extent = np.linalg.norm(np.ptp(a[:, 1:3], axis=0)) / scale
            if extent < 0.35 or a[:, 3].max() < 0.25:
                continue
            # Bound support to the local flight. A long stationary tail must
            # not own subsequent points just because it was detected often.
            ids = a[:, 0].astype(int)
            times = ts[ids]
            lo = times.searchsorted(times - 0.16)
            hi = times.searchsorted(times + 0.16) - 1
            travel = np.linalg.norm(a[hi, 1:3] - a[lo, 1:3], axis=1) / scale
            strength = np.minimum(a[:, 3], 1).mean()
            for j, (i, x, y, s) in enumerate(path):
                if travel[j] < 0.18:
                    continue
                score = (
                    min(1, travel[j] / 2)
                    + min(1, (hi[j] - lo[j]) / 8)
                    + 0.5 * strength
                    + 0.2 * min(1, s)
                    - 0.08 * abs(x - center[0]) / scale
                )
                xy = [x, y]
                bonus = max(
                    ((0.25 + v) * math.exp(-2 * (math.dist(xy, u) / h)**2)
                     for u, h, v in hands[i]), default=0.0
                )
                for name in (direction, "both", "motion"):
                    value = score + (bonus if name == "motion" else 0)
                    if value > best[name].get(i, (0,))[0]:
                        best[name][i] = value, xy
    return {
        name: dict(track, samples=[
            dict(time_s=float(ts[i]), pixel=row[i][1]) for i in sorted(row)
        ]) for name, row in best.items()
    }


def main():
    import argparse
    import json
    from pathlib import Path

    from lens import Lens

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("track", "candidates", "weak", "output", "--zoom", "--players", "--lens"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()

    def read(p):
        return json.loads(p.read_text()) if p else None

    tr = read(args.track)
    lens = None
    if args.lens:
        lens = Lens.from_calibration(read(args.lens), tr["camera"]["image_size_px"])
    tracks = views(tr, read(args.candidates), read(args.weak), read(args.zoom),
                   read(args.players), lens)
    with args.output.open("x") as stream:
        print(json.dumps(tracks["motion" if args.players else "both"], allow_nan=False),
              file=stream)


if __name__ == "__main__":
    main()
