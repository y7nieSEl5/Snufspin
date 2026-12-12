"""Extract Tennis frames at T-DEED's documented 398 × 224 input size."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2


def extract(pilot, folder, row):
    clip = row["video"]
    capture = cv2.VideoCapture(str(pilot / clip / "clean.mp4"), cv2.CAP_FFMPEG,
                               [cv2.CAP_PROP_N_THREADS, 2])
    destination = folder / "frames" / clip
    destination.mkdir(parents=True)
    source_frame = 0
    try:
        if not capture.isOpened() or not 59 < capture.get(cv2.CAP_PROP_FPS) <= 60:
            raise ValueError(f"Expected a roughly 60 fps source for {clip}")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if source_frame % 2 == 0:
                path = destination / f"{source_frame // 2:06d}.jpg"
                if not cv2.imwrite(str(path), cv2.resize(frame, (398, 224))):
                    raise OSError(f"Could not write {path}")
            source_frame += 1
    finally:
        capture.release()
    if source_frame != 2 * row["num_frames"]:
        raise ValueError(f"Unexpected number of frames in {clip}")


def prepare(pilot, manifest, output):
    rows = json.loads(manifest.read_text())
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for _ in pool.map(lambda row: extract(pilot, output, row), rows):
            pass
    (output / "videos.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "manifest", "output"):
        parser.add_argument(name, type=Path)
    prepare(**vars(parser.parse_args()))
