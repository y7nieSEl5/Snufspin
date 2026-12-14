"""Separate unlabeled October overlap, excluded from all detector updates."""

import argparse
import json
import subprocess

import cv2
import numpy as np

from auto_paint import refine
from fresh_batch import ROOT, SOURCES, pts, sha
from impact_peaks import DEST, capture
from lens import Lens
from wasb_adapt import init

# Audio offsets select a coarse common window only. Require a visual sync check.
START = {83: 3000, 84: 118, 85: 104}


def profile(i, size):
    s = SOURCES[i]
    if s["session"] != "10_16_2025_16_00_court5" or i not in START:
        raise ValueError("Unexpected source")
    c = json.loads((ROOT / s["calibration"]).read_text())
    if c["annotation_file"].replace("/ ", "/") != s["video"]:
        raise ValueError("Unmatched camera")
    return Lens.from_calibration(c, size), c


def record(i):
    path = DEST / f"view{i}.mp4"
    return path, json.loads(path.with_suffix(".json").read_text())


def prepare(i):
    DEST.mkdir(exist_ok=True)
    s = SOURCES[i]
    profile(i, (1920, 1080))
    path = DEST / f"view{i}.mp4"
    if not path.exists():
        tmp = path.with_suffix(".tmp.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-nostdin",
                "-y",
                "-threads",
                "4",
                "-ss",
                str(START[i]),
                "-i",
                str(ROOT / s["video"]),
                "-map",
                "0:v:0",
                "-an",
                "-t",
                "180",
                "-vf",
                "scale=1920:-2,setpts=PTS-STARTPTS",
                "-fps_mode",
                "passthrough",
                "-enc_time_base",
                "-1",
                "-c:v",
                "libx264",
                "-threads",
                "4",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-bf",
                "0",
                "-g",
                "15",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(path)
    times = pts(path)
    if times[0] != 0 or abs(times[-1] - 180) > 0.2 or min(np.diff(times)) <= 0:
        raise ValueError("Incomplete view")
    cap = cv2.VideoCapture(str(path))
    images = []
    for j in np.linspace(0, len(times) - 10, 11):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(j))
        ok, im = cap.read()
        if not ok:
            raise ValueError("Missing frame")
        images.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    cap.release()
    lens, c = profile(i, images[0].shape[::-1])
    cam = {"position_m": c["t_c2w"], "world_to_camera": c["R_w2c"], **lens.intrinsics()}
    camera, report = refine(lens.image(np.median(images, axis=0).astype("uint8")), cam)
    row = {"id": path.stem, "video_sha256": sha(path), "frame_times_s": times, "camera": camera}
    path.with_suffix(".json").write_text(json.dumps(row))
    print(i, len(times), report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("i", type=int, choices=tuple(START))
    parser.add_argument("--detect", action="store_true")
    a = parser.parse_args()
    if a.detect:
        model, *_ = init()
        capture(f"view{a.i}", 512, model, source=record(a.i))
    else:
        prepare(a.i)
