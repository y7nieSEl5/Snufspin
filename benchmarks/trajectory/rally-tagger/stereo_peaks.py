"""Recover subthreshold heatmap peaks on frozen P2/P3 and V4/V5 videos."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from snufspin.video import probe_video
from snufspin.wasb import run_wasb

from score import index, read_rows
from stereo_batch import OUT

GROUPS = {
    "tripod": (Path("../tripod/batch"), ("p2", "p3")),
    "elevated": (Path("../validation"), ("v4", "v5")),
}


def capture(group):
    OUT.mkdir(exist_ok=True)
    base, keys = GROUPS[group]
    rows = index(read_rows(base / "reference/tracks.jsonl"))
    upstream = Path.home() / "Projects/snufspin-tracker-benchmark/upstream"
    for key in keys:
        dest = OUT / f"{key}-peaks.json"
        if dest.exists():
            continue
        row = rows[key]
        cache = json.loads((base / key / "candidates.json").read_text())
        capture_one(base / key / "clip.mp4", row, cache, dest, upstream)


def capture_one(source, row, cache, dest, upstream):
    weak = [[] for _ in row["frame_times_s"]]
    kernel = np.ones((5, 5), np.uint8)

    def peaks(frame, hm, affine, weak=weak, kernel=kernel):
        if hm.max() < 0.1:
            return
        y, x = np.nonzero((hm >= 0.1) & (hm <= 0.5) & (hm == cv2.dilate(hm, kernel)))
        for a, b in zip(x, y, strict=True):
            u, v = affine @ [a, b, 1]
            weak[frame].append([float(u), float(v), float(hm[b, a])])

    blobs = []

    def collect(i, points, blobs=blobs):
        assert len(blobs) == i
        blobs.append([[float(q) for q in (*p["xy"], p["score"])] for p in points])

    video = probe_video(source)
    track = run_wasb(
        video,
        upstream / "wasb",
        upstream / "fpfilter/pretrained_weights/wasb_tennis_best.pth.tar",
        "cuda",
        candidate_sink=collect,
        heatmap_sink=peaks,
    )
    if (
        list(video.timestamps_s) != row["frame_times_s"]
        or track["video_sha256"] != row["video_sha256"]
        or cache["video_sha256"] != row["video_sha256"]
        or len(blobs) != len(cache["blobs"])
    ):
        raise ValueError("Wrong source")
    different = sum(x != y for x, y in zip(blobs, cache["blobs"], strict=True))
    print(row["id"], len(blobs), sum(map(len, weak)), different, flush=True)
    with dest.open("x") as stream:
        json.dump(
            {"video_sha256": track["video_sha256"], "weak": weak, "different": different},
            stream,
            allow_nan=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=[*GROUPS, "single"])
    parser.add_argument(
        "--input", nargs=4, type=Path, metavar=("VIDEO", "TRACK", "CACHE", "OUTPUT")
    )
    parser.add_argument(
        "--upstream",
        type=Path,
        default=Path.home() / "Projects/snufspin-tracker-benchmark/upstream",
    )
    args = parser.parse_args()
    if args.group == "single":
        if not args.input:
            parser.error("single requires --input")
        source, track, cache, dest = args.input
        (row,) = read_rows(track)
        capture_one(source, row, json.loads(cache.read_text()), dest, args.upstream)
    else:
        capture(args.group)
