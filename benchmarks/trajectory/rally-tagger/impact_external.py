"""Score unseen overhead projections from synchronized short intervals."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from snufspin.video import probe_video
from snufspin.wasb import run_wasb

from adapt_score import raw_path
from impact_ablation import variants
from impact_apply import fused_paths
from impact_fast import paths
from impact_motion import capture, read
from impact_overlap import profile, record
from impact_peaks import DEST
from impact_rank import load_net
from motion_support import recover
from stereo_audit import path_for, replace

CACHE = DEST / "external-cache.json"


def detect():
    path, row = record(83)
    video = probe_video(path)
    weak = [[] for _ in video.timestamps_s]
    kernel = np.ones((5, 5), np.uint8)

    def peaks(i, hm, affine):
        if hm.max() < 0.10:
            return
        y, x = np.nonzero((hm >= 0.10) & (hm <= 0.5) & (hm == cv2.dilate(hm, kernel)))
        for a, b in zip(x, y, strict=True):
            u, v = affine @ [a, b, 1]
            weak[i].append([float(u), float(v), float(hm[b, a])])

    blobs = []

    def collect(i, points):
        if i != len(blobs):
            raise ValueError("Detector clock mismatch")
        blobs.append([[float(q) for q in (*p["xy"], p["score"])] for p in points])
        if i % 1000 == 0:
            print(i, flush=True)

    upstream = Path.home() / "Projects/snufspin-tracker-benchmark/upstream"
    track = run_wasb(
        video,
        upstream / "wasb",
        upstream / "fpfilter/pretrained_weights/wasb_tennis_best.pth.tar",
        "cuda",
        candidate_sink=collect,
        heatmap_sink=peaks,
    )
    if (
        track["video_sha256"] != row["video_sha256"]
        or list(video.timestamps_s) != row["frame_times_s"]
        or len(blobs) != len(weak)
    ):
        raise ValueError("Unmatched camera")
    selected = {
        d["frame"]: [d["x_px"], d["y_px"]]
        for d in track["ball_track"]
        if d["provenance"] == "measured"
    }
    with CACHE.open("x") as f:
        json.dump(
            {
                "weak": weak,
                "blobs": blobs,
                "selected": selected,
                "video_sha256": row["video_sha256"],
            },
            f,
        )


def score():
    _, row = record(83)
    labels = json.loads((DEST / "external-points.json").read_text())
    if labels["video_sha256"] != row["video_sha256"]:
        raise ValueError("Wrong projection target")
    cache = json.loads(CACHE.read_text())
    lens, _ = profile(83, row["camera"]["image_size_px"])
    original = raw_path(row, cache)
    motion = read(row)
    chosen, _, ranked, reverse = fused_paths(
        row, cache, motion, lens, load_net(DEST / "rank"), load_net(DEST / "native")
    )
    tracks = {
        "original": lens.path(original),
        "extend": lens.path(recover(row["frame_times_s"], original, cache["weak"], True)),
        "ranked": path_for(ranked),
        "rev50": path_for(chosen),
        "union50": path_for(reverse),
    }
    tracks.update(variants(replace(row, tracks["original"]), chosen))
    for name, points in paths(row, cache, motion):
        tracks[name] = lens.path(points)
    report = {}
    for kind in ("all", "screened"):
        data = labels[kind]
        ids = list(map(int, data))
        if not ids:
            continue
        centers = np.array(list(data.values()))
        report[kind] = {}
        for name, path in tracks.items():
            errors = np.linalg.norm(
                centers - np.array([path.get(i, [np.inf, np.inf]) for i in ids]), axis=1
            )
            if name == "original":
                before = errors <= 12
            report[kind][name] = {
                "total": len(ids),
                "within8": int((errors <= 8).sum()),
                "within12": int((errors <= 12).sum()),
                "within20": int((errors <= 20).sum()),
                "gain": int((~before & (errors <= 12)).sum()),
                "loss": int((before & (errors > 12)).sum()),
            }
    (DEST / "external.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("detect", "motion", "score"))
    a = p.parse_args()
    if a.action == "detect":
        detect()
    elif a.action == "motion":
        capture("view83", record(83))
    else:
        score()
