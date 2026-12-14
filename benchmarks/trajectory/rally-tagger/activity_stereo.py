"""Training-only check for using triangulated flights as weak activity labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from frame_data import sha256
from gap_views import rays
from score import index, read_rows
from stereo_check import intersect
from track_paths import associate


def prepare(dest):
    from fresh_batch import ROOT, SOURCES, candidates, encode, pts, save_track

    dest.mkdir()
    # The two Feb 27 cameras began recording about 15 seconds apart.
    src = SOURCES[28]
    if src["date"] != "02_27_2026" or src["session"] != SOURCES[29]["session"]:
        raise ValueError("Expected the Feb 27 training pair")
    cal = json.loads((ROOT / src["calibration"]).read_text())
    if cal["annotation_file"].replace("/ ", "/") != src["video"]:
        raise ValueError("Calibration mismatch")
    video = dest / "clip.mp4"
    encode(ROOT / src["video"], video, 1395, 180)
    digest = sha256(video)
    inputs = candidates(
        video, {"times": pts(video), "video_sha256": digest}, dest / "candidates.json"
    )
    save_track(dest, video, "partner", cal, digest, *inputs)


def flight_windows(points):
    # Require a coherent, near-linear, down-court segment over 300 ms.
    t, xyz, err = points
    valid = err < 0.15
    t, xyz = t[valid], xyz[valid]
    accepted = []
    for center in np.arange(0.15, 180, 0.1):
        i, j = t.searchsorted([center - 0.15, center + 0.15])
        if j - i < 6 or t[j - 1] - t[i] < 0.18:
            continue
        a = t[i:j] - center
        design = np.column_stack((np.ones(len(a)), a))
        b, v = np.linalg.lstsq(design, xyz[i:j], rcond=None)[0]
        rms = np.sqrt(np.mean(np.sum((xyz[i:j] - b - a[:, None] * v) ** 2, axis=1)))
        if rms < 0.14 and 6 < abs(v[0]) < 55 and abs(b[1] - 5.485) < 6 and b[2] > 0.08:
            accepted.append(float(center))
    return accepted


def audit(dest):
    ref = index(read_rows(Path("../abcd/reviewed-final/train.jsonl")))["train2"]
    cache = json.loads(Path("../weak/train2.json").read_text())
    if ref["recording"] != "02_27_2026" or cache["video_sha256"] != ref["video_sha256"]:
        raise ValueError("Training pair mismatch")
    times = ref["frame_times_s"]
    prior = {int(i): p for i, p in cache["selected"].items()}
    track = associate(times, cache["blobs"], prior, ref["camera"]["image_size_px"])
    camera = json.loads(Path("../auto-paint/train2.json").read_text())["camera"]
    a = rays(
        {
            "camera": camera,
            "samples": [{"time_s": times[i], "pixel": track[i]} for i in sorted(track)],
        }
    )
    b = rays(next(read_rows(dest / "input.jsonl")))

    def support(dt):
        t, _, err = intersect(a, b, dt)
        return np.histogram(t, [0, 90, 180], weights=np.exp(-0.5 * (err / 0.08) ** 2))[0]

    grid = np.arange(-480, 481) / 60.0
    values = np.array([support(dt) for dt in grid])
    offsets = grid[values.argmax(0)]
    ratio = values.max(0) / np.maximum(1.0, np.median(values, 0))
    ok = abs(offsets[0] - offsets[1]) <= 0.034 and ratio.min() > 3
    result = {"offsets": offsets.tolist(), "peak_ratios": ratio.tolist(), "aligned": bool(ok)}
    if ok:
        # Freeze first-half alignment before judging the latter half against
        # training marks. Absence of a segment conveys no negative label.
        marks = flight_windows(intersect(a, b, offsets[0]))
        valid = [
            t for t in marks if t >= 90 and any(l <= t <= r for l, r in ref["coverage_s"]["hit"])
        ]
        dead = sum(any(l <= t < r for l, r in ref["downtime_s"]) for t in valid)
        result.update(windows=len(marks), scored=len(valid), in_downtime=dead)
        with (dest / "proposals.json").open("x") as f:
            json.dump(marks, f)
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    if args.prepare:
        prepare(args.dest)
    audit(args.dest)
