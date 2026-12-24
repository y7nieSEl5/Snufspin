"""Frozen session split, stable 90-second excerpts and court survey frames."""

import argparse
from pathlib import Path

import cv2
import numpy as np

# West PTS is the common clock. Approximate east-minus-west offsets only
# initialize alignment. All cameras from one recording share the same split.
SESSIONS = {
    "09": ("validation", 26, (70, 185, 300, 430, 525, 620)),
    "27": ("validation", -15, (1520, 1615, 1760, 1860, 1980, 2100, 2210, 2320, 2440, 2550)),
    "06": ("test", -25, (620, 715, 810, 910, 1020, 1120, 1220, 1320, 1420, 1550, 1660, 1780, 1880)),
    "22": ("test", 212, (185, 350, 580, 695, 815, 970, 1090, 1200, 1720)),
}

# Half-court sideline pairs, reserved before evaluating the scaled models.
# Each tuple selects the date, west recording and east recording.
SIDELINE = {
    "23": ("01_23", "02", "01"),
    "03": ("03_03", "03", "01"),
    "26": ("02_26", "02", "03"),
    "24": ("02_24", "01", "03"),
    "25": ("02_25", "02", "04"),
}
HOLDOUT = {
    "23": ("holdout", 30, tuple(range(300, 2200, 100))),
    "03": ("holdout", 99, tuple(t for t in range(1200, 3200, 100) if t % 300 != 200)),
    "26": ("holdout", -850, (900, 1000, 1100, 1350, 1450, 1600, 1700, 1850, 1950, 2100,
                             2200, 2350, 2450, 2600, 2700, 3000, 3100, 3350)),
}
# Separate recordings reserved before looking at any v5 predictions.
BLIND = {
    "24": ("blind", -94, (135, *range(240, 2641, 160), 2740)),
    "25": ("blind", -156, tuple(range(3440, 5721, 95))),
}
ALL_SESSIONS = SESSIONS | HOLDOUT | BLIND

# Frozen paint survey before adding more rally windows from the same mounts.
SURVEY = {
    "09": (185, 300, 430, 620),
    "27": (1520, 1760, 2100, 2550),
    "06": (620, 1020, 1550),
    "22": (185, 350, 580, 970, 1720),
}


def select_sessions(parser):
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--holdout", dest="sessions", action="store_const", const=HOLDOUT)
    subset.add_argument("--blind", dest="sessions", action="store_const", const=BLIND)
    parser.set_defaults(sessions=SESSIONS)


def video(root, day, side):
    if day in SIDELINE:
        date, west, east = SIDELINE[day]
        index = west if side == "W" else east
        path, = root.glob(f"{date}_2026_*/*_{side}_{index}_*.mp4")
    elif day == "27":
        index = 3 if side == "W" else 4
        path, = root.glob(f"02_27*/*_X_{index}_*.mp4")
    else:
        path, = root.glob(f"03_{day}_2026_*/*_[NS]{side}_*.mp4")
    return path


def survey(root, output, sessions=SESSIONS):
    output.mkdir(parents=True, exist_ok=True)
    for day, (_, offset, starts) in sessions.items():
        for side in "WE":
            path = video(root, day, side)
            name = day + side
            folder = root / "camera_calibration" / path.parent.name
            cal, = [f for f in folder.glob("*/calib.json") if f.parent.name.strip() == path.stem.strip()]
            (output / f"{name}.json").write_bytes(cal.read_bytes())
            capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 4])
            try:
                if day in SIDELINE:
                    timestamps = np.load(path.with_name(path.stem + "_timestamps.npy"))
                    np.savez(output / f"{name}-clock.npz", timestamps_s=timestamps / 1000,
                             frames=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                             fps=capture.get(cv2.CAP_PROP_FPS))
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
    select_sessions(parser)
    args = parser.parse_args()
    survey(args.dataset, args.output, args.sessions)
