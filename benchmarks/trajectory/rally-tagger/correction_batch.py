"""Build a private correction-only queue around existing unresolved hit times."""

import argparse
import json
import math
from collections import Counter

import cv2
import numpy as np

from adapt_score import cache_for, raw_path
from motion_support import anchors, recover
from reproject import distinct
from wasb_adapt import OUT, file_sha256, load, video_row

BUNDLE = OUT / "corrections"


def cases():
    misses = load(OUT / "misses.json")
    for key in sorted({v["id"] for v in misses}):
        path, row = video_row(key)
        items = [item for item in misses if item["id"] == key]
        if (
            any(x["video_sha256"] != row["video_sha256"] for x in items)
            or file_sha256(path) != row["video_sha256"]
        ):
            raise ValueError("Wrong review video")
        times = np.asarray(row["frame_times_s"])
        windows = []
        for m in items:
            center = int(np.argmin(abs(times - m["time_s"])))
            if abs(times[center] - m["time_s"]) > 0.03:
                raise ValueError("Unmatched contact")
            frames = [i for i in range(center - 12, center + 13, 3) if 0 <= i < len(times)]
            windows.append((center, frames, m))
        yield key, path, row, windows


def pictures():
    BUNDLE.mkdir(mode=0o700)
    images = BUNDLE / "images"
    images.mkdir()
    for key, path, row, windows in cases():
        needed = {i for _, ids, _ in windows for i in ids}
        cap = cv2.VideoCapture(str(path))
        try:
            for i in range(max(needed) + 1):
                if not cap.grab():
                    raise ValueError("Video truncated")
                if i not in needed:
                    continue
                ok, image = cap.retrieve()
                if not ok or list(image.shape[1::-1]) != row["camera"]["image_size_px"]:
                    raise ValueError("Dimension mismatch")
                if not cv2.imwrite(
                    str(images / f"{key}-{i}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 93]
                ):
                    raise ValueError("JPEG write failed")
        finally:
            cap.release()
        print(key, len(needed), flush=True)


def picks(i, primary, backup, raw, adapted, size, extended=None):
    # Do not guess the ball's position from the fact a hit was marked.
    options = []
    for source, point in (
        ("bridge", primary.get(i)),
        ("adapted", backup.get(i)),
        ("extend", extended),
    ):
        if point is not None and not any(math.dist(point, p["xy"]) < 6 for p in options):
            options.append({"source": source, "xy": point})
    proposal = options[0] if options else None
    for x, y, _ in distinct(raw[i] + adapted[i], size):
        if not any(math.dist((x, y), p["xy"]) < 6 for p in options):
            options.append({"source": "candidate", "xy": [x, y]})
    return proposal, options[:6]


def manifest(folder):
    records = []
    stats = {}
    for key, path, row, windows in cases():
        cache = cache_for(key)
        tuned = load(folder / f"{key}.json")["tuned"]
        old = raw_path(row, cache)
        new = raw_path(row, tuned)
        times = row["frame_times_s"]
        size = row["camera"]["image_size_px"]
        primary = recover(times, old, cache["weak"])
        extended = recover(times, old, cache["weak"], extend=True)
        moving = np.asarray([times[i] for i in anchors(times, primary)])
        counts = Counter()
        for center, ids, m in windows:
            frames = []
            t = m["time_s"]
            a, b, c = moving.searchsorted([t - 0.25, t, t + 0.25])
            sides = int(b - a >= 3) + int(c - b >= 3)
            counts[f"moving_{sides}"] += 1
            counts["weak_score"] += int(m["peak"] >= 0.1)
            for i in ids:
                image = f"images/{key}-{i}.jpg"
                if not (BUNDLE / image).is_file():
                    raise ValueError("Missing review frame")
                proposal, options = picks(
                    i, primary, new, cache["blobs"], tuned["blobs"], size, extended.get(i)
                )
                counts["prefilled"] += int(proposal is not None)
                if proposal:
                    counts[proposal["source"]] += 1
                counts["available"] += int(bool(options))
                counts["frames"] += 1
                frames.append(
                    {
                        "frame": i,
                        "time_s": times[i],
                        "image": image,
                        "proposal": proposal,
                        "options": options,
                    }
                )
            records.append({**m, "center": center, "size": size, "sides": sides, "frames": frames})
        counts["hits"] = len(windows)
        stats[key] = dict(counts)
    print(stats)
    (BUNDLE / "review.json").write_text(json.dumps(records, allow_nan=False))
    (OUT / "coverage.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("pictures", "manifest"))
    p.add_argument("--steps", type=int, default=240)
    args = p.parse_args()
    if args.action == "pictures":
        pictures()
    else:
        manifest(OUT / f"replay-{args.steps}")
