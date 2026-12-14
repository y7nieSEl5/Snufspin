"""Training-only stereo proxy for paired position errors, component masses and gaps."""

import argparse
import json
from pathlib import Path

import numpy as np

from gap_views import rays
from score import index, read_rows
from stereo_check import intersect
from track_paths import associate
from wasb_replay import mass


def estimate(points, time):
    # Omit the target exposure from both the fit and the support checks.
    ts, xyz, errors = points
    lo, hi = np.searchsorted(ts, [time - 0.15, time + 0.15])
    dt = ts[lo:hi] - time
    use = (abs(dt) > 1e-5) & (errors[lo:hi] < 0.15)
    dt = dt[use]
    p = xyz[lo:hi][use]
    if len(dt) < 7 or sum(dt < 0) < 2 or sum(dt > 0) < 2 or np.ptp(dt) < 0.18:
        return None
    x = np.column_stack([np.ones(len(dt)), dt, dt**2])
    coeff = np.linalg.lstsq(x, p, rcond=None)[0]
    b, v, _ = coeff
    residual = np.sqrt(np.mean(np.sum((p - x @ coeff) ** 2, axis=1)))
    if residual > 0.10 or not 6 < abs(v[0]) < 55 or b[2] < 0.08 or abs(b[1] - 5.485) > 6:
        return None
    return b


def blocks_for_pair(dest):
    row = index(read_rows(Path("../abcd/reviewed-final/train.jsonl")))["train2"]
    data = json.loads(Path("../weak/train2.json").read_text())
    if row["recording"] != "02_27_2026" or data["video_sha256"] != row["video_sha256"]:
        raise ValueError("Expected February training camera")
    times = row["frame_times_s"]
    cam = json.loads(Path("../auto-paint/train2.json").read_text())["camera"]
    size = np.asarray(cam["image_size_px"])
    selected = {int(i): p for i, p in data["selected"].items()}
    track = associate(times, data["blobs"], selected, size.tolist())
    a = rays(
        {"camera": cam, "samples": [{"time_s": times[i], "pixel": track[i]} for i in sorted(track)]}
    )
    other = next(read_rows(dest / "input.jsonl"))
    if (
        other["id"] != "partner"
        or json.loads((dest / "candidates.json").read_text())["video_sha256"]
        != other["video_sha256"]
    ):
        raise ValueError("Wrong partner")
    b = rays(other)
    # Same lag selection as activity_stereo, with a consistency check across halves.
    grid = np.arange(-480, 481) / 60

    def support(offset):
        t, _, err = intersect(a, b, offset)
        return np.histogram(t, [0, 90, 180], weights=np.exp(-0.5 * (err / 0.08) ** 2))[0]

    values = np.array([support(dt) for dt in grid])
    offsets = grid[values.argmax(0)]
    if abs(offsets[0] - offsets[1]) > 0.034 or np.any(
        values.max(0) < 3 * np.maximum(1, np.median(values, 0))
    ):
        raise ValueError("Ambiguous sync")
    points = intersect(a, b, offsets[0])
    blocks = []
    last = -2
    errors = []
    for i, time in enumerate(times):
        p = estimate(points, time)
        if p is None:
            continue
        x = cam["world_to_camera"] @ (p - cam["position_m"])
        pixel = cam["principal_px"] + x[:2] / x[2] * cam["focal_px"]
        if x[2] <= 0 or (pixel < 0).any() or (pixel >= size).any():
            continue
        if i != last + 1:
            blocks.append([])
            start = time
        last = i
        if i in selected:
            m = mass(data["blobs"][i], selected[i])
            if not m:
                raise ValueError("Selected blob missing")
            d = selected[i] - pixel
            errors.append([m, np.linalg.norm(d)])
        else:
            m = 0.0
            d = np.zeros(2)
        blocks[-1].append([time - start, *(d / size), m])
    m, e = np.asarray(errors).T
    print(
        "supported, observed, >=20 px, runs",
        sum(map(len, blocks)),
        len(m),
        sum(e >= 20),
        len(blocks),
    )
    for group in [m > 0, m < 4, m >= 4]:
        if group.any():
            print(
                "n, score, proxy residual p50/p90",
                sum(group),
                np.quantile(m[group], [0.5, 0.9]),
                np.quantile(e[group], [0.5, 0.9]),
            )
    return blocks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    blocks = blocks_for_pair(args.pair)
    with args.output.open("x") as f:
        json.dump(blocks, f, allow_nan=False)
