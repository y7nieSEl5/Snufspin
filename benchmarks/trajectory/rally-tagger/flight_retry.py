"""Retry Stage 2 on the dominant smooth path of a single supplied contact interval."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from score import read_rows


def clean(shot):
    """Discard short off-path excursions without synthesizing missing observations."""
    obs = shot["input"]["detections"]
    if len(obs) < 11:
        return None
    t = np.array([p["time_s"] for p in obs])
    xy = np.array([p["pixel"] for p in obs]) * 1700 / np.array(shot["input"]["camera"]["focal_px"])
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError("Unordered flight samples")
    v = np.diff(xy, axis=0) / dt[:, None]
    # A change of court can mimic a plausible velocity across a missed interval.
    # Split into fragments, then compare end velocities across each proposed gap.
    split = (dt > 0.07) | (np.linalg.norm(v, axis=1) > 2700)
    bad = np.linalg.norm(np.diff(v, axis=0), axis=1) > 1350
    fast = np.linalg.norm(v[1:], axis=1) > np.linalg.norm(v[:-1], axis=1)
    split[1:] |= bad & fast
    split[:-1] |= bad & ~fast
    chunks = [a for a in np.split(np.arange(len(t)), np.flatnonzero(split) + 1) if len(a) >= 3]
    if not chunks:
        return None
    paths = []
    for j, part in enumerate(chunks):
        b = part[0]
        vb = np.median(v[part[:4][:-1]], axis=0)
        previous = []
        for i in range(j):
            left = chunks[i]
            a = left[-1]
            gap = t[b] - t[a]
            if gap > 0.40:
                continue
            va = np.median(v[left[-4:][:-1]], axis=0)
            delta = xy[b] - xy[a]
            error = abs(delta - (va + vb) * gap / 2)
            if error[0] > 10 + gap * 200 or error[1] > 13 + gap * 460:
                continue
            if np.linalg.norm(delta) > 10 + gap * 2400:
                continue
            if len(paths[i]) > len(previous):
                previous = paths[i]
        paths.append(previous + list(part))
    keep = max(paths, key=len)
    if (
        len(keep) < 10
        or len(keep) == len(t)
        or t[keep[-1]] - t[keep[0]] < 0.35
        or t[keep[0]] > 0.24
    ):
        return None
    data = dict(shot["input"], detections=[obs[i] for i in keep], duration_s=t[keep[-1]])
    token = hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()[
        :16
    ]
    return {"id": shot["id"] + "-retry-" + token, "input": data}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with a.output.open("x") as f:
        for shot in read_rows(a.input):
            retry = clean(shot)
            if retry:
                print(json.dumps(retry, allow_nan=False), file=f)
