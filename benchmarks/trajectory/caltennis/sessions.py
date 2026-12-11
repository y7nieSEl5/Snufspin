"""Frozen session split, stable 90-second excerpts and court survey frames."""

import argparse
from pathlib import Path

import cv2

# West PTS is the common clock. Approximate east-minus-west offsets only
# initialize alignment. All cameras from one recording share the same split.
SESSIONS = {
    "09": ("validation", 26, (70, 185, 300, 430, 525, 620)),
    "27": ("validation", -15, (1520, 1615, 1760, 1860, 1980, 2100, 2210, 2320, 2440, 2550)),
    "06": ("test", -25, (620, 715, 810, 910, 1020, 1120, 1220, 1320, 1420, 1550, 1660, 1780, 1880)),
    "22": ("test", 212, (185, 350, 580, 695, 815, 970, 1090, 1200, 1720)),
}

# Frozen paint survey before adding more rally windows from the same mounts.
SURVEY = {
    "09": (185, 300, 430, 620),
    "27": (1520, 1760, 2100, 2550),
    "06": (620, 1020, 1550),
    "22": (185, 350, 580, 970, 1720),
}


def video(root, day, side):
    if day == "27":
        index = 3 if side == "W" else 4
        path, = root.glob(f"02_27*/*_X_{index}_*.mp4")
    else:
        path, = root.glob(f"03_{day}_2026_*/*_[NS]{side}_*.mp4")
    return path


def survey(root, output):
    output.mkdir(parents=True, exist_ok=True)
    for day, (_, offset, starts) in SESSIONS.items():
        for side in "WE":
            path = video(root, day, side)
            name = day + side
            cal = root / "camera_calibration" / path.parent.name / path.stem / "calib.json"
            (output / f"{name}.json").write_bytes(cal.read_bytes())
            capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 4])
            try:
                for start in starts:
                    t = start + 45 + (offset if side == "E" else 0)
                    capture.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
                    ok, frame = capture.read()
                    target = output / f"{name}-{start}.jpg"
                    if not ok or not cv2.imwrite(str(target), frame, [cv2.IMWRITE_JPEG_QUALITY, 96]):
                        raise ValueError(f"failed to sample {path} at {t}")
            finally:
                capture.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    survey(args.dataset, args.output)
