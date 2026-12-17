"""Independent, label-free transient point proposals from verified review videos."""

import argparse
import hashlib
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from lens import Lens

PROFILES = {"p2": 0, "p3": 0, "t1": 1, "t2": 2, "t3": 3, "v4": 4, "v5": 4}
COUNT = 32


def peaks(history):
    # Compare both sides of the current frame. Green-channel brightening and
    # blue-channel darkening let a yellow ball stand out against bright paint.
    g, b = history[4]
    inc = cv2.subtract(g, cv2.max(history[0][0], history[8][0]))
    dec = cv2.subtract(cv2.min(history[0][1], history[8][1]), b)
    yellow = cv2.subtract(g, b)
    raw = cv2.addWeighted(inc, 1, cv2.min(dec, yellow), 0.65, 0)
    value = cv2.subtract(
        cv2.blur(raw, (3, 3)), cv2.convertScaleAbs(cv2.blur(raw, (15, 15)), alpha=1.5)
    )
    mask = cv2.bitwise_and(
        cv2.compare(value, cv2.dilate(value, None, iterations=4), cv2.CMP_EQ),
        cv2.compare(value, 10, cv2.CMP_GT),
    )
    points = cv2.findNonZero(mask)
    result = np.zeros((COUNT, 4), np.float32)
    if points is None or not points.size:
        return result
    x, y = points.reshape(-1, 2).T
    quality = value[y, x]
    order = np.argsort(-quality.astype(int), kind="stable")[:COUNT]
    result[: len(order)] = np.stack([x, y, quality, yellow[y, x]], 1)[order]
    return result


def capture(args):
    folder, dest, k, cal = args
    cv2.setNumThreads(1)
    path = folder / (k + ".mp4")
    meta = json.loads(path.with_suffix(".json").read_text())
    with path.open("rb") as f:
        if meta["id"] != k or hashlib.file_digest(f, "sha256").hexdigest() != meta["proxy_sha256"]:
            raise ValueError("Wrong proxy")
    cap = cv2.VideoCapture(str(path))
    n = len(meta["times"])
    data = np.zeros((n, COUNT, 4), np.float32)
    size = np.array([cap.get(3), cap.get(4)])
    q = deque(maxlen=9)
    try:
        for i in range(n):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Short proxy")
            q.append((cv2.extractChannel(frame, 1), cv2.extractChannel(frame, 0)))
            if len(q) == 9:
                data[i - 4] = peaks(q)
        if cap.grab():
            raise ValueError("Long proxy")
    finally:
        cap.release()
    lens = Lens.from_calibration(cal, [1920, 1088])
    # Use the same virtual camera as the detector track and pose reports.
    pixels = (data[:, :, :2] + 0.5) * np.array(lens.size) / size - 0.5
    if lens.d.size:
        undistort = cv2.fisheye.undistortPoints if lens.fisheye else cv2.undistortPoints
        pixels = undistort(pixels.reshape(-1, 1, 2), lens.k, lens.d, P=lens.k).reshape(pixels.shape)
    valid = ((pixels >= 0) & (pixels < lens.size)).all(2)
    data[:, :, :2] = pixels
    data[~valid] = 0
    with (dest / f"{k}-pixels.npz").open("xb") as f:
        np.savez_compressed(
            f,
            points=data,
            video_sha256=meta["video_sha256"],
            times=meta["times"],
            focal=lens.k.diagonal()[:2],
        )
    print(k, n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("review", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--dataset",
        type=Path,
        help="CalTennis root with camera_calibration. Otherwise read dest/lens.json",
    )
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--clips", nargs="+", default=["v4", "t3", "v5", "t2", "p2", "t1", "p3"], choices=PROFILES
    )
    args = p.parse_args()
    manifest = Path(__file__).with_name("caltennis-split.jsonl").read_text().splitlines()
    entries = [json.loads(manifest[i]) for i in (41, 61, 62, 63, 83)]
    if args.dataset:
        cal = [json.loads((args.dataset / e["calibration"]).read_text()) for e in entries]
    else:
        cal = json.loads((args.dest / "lens.json").read_text())
    if any(c["annotation_file"] != e["video"] for c, e in zip(cal, entries, strict=True)):
        raise ValueError("Wrong calibration order")
    paths = {
        "t": args.review / "test",
        "v": args.review.parents[1] / "rally-validation/validation",
        "p": args.review.parents[1] / "rally-tripod/tripod",
    }
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(capture, [(paths[k[0]], args.dest, k, cal[PROFILES[k]]) for k in args.clips]))
