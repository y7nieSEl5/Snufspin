"""Collect only development partners for the multi-view WASB audit on sc4."""

import argparse
import json
from pathlib import Path

from fresh_batch import ROOT, SOURCES, candidates, encode, pts, save_track, sha

# Primary recording, offset in it, and nominal simultaneous partner starts.
# The coarse wall-clock offsets are checked against moving rays downstream.
PAIRS = {
    "train1": (28, 900, [(29, 885), (26, 943), (27, 918)]),
    "train2": (29, 1380, [(28, 1395), (26, 1438), (27, 1413)]),
    "train3": (45, 700, [(44, 725), (42, 795), (43, 755)]),
    "train4": (44, 1020, [(45, 995), (42, 1090), (43, 1050)]),
}
OUT = Path("audit-stereo")


def collect(key, slot):
    i, start, partners = PAIRS[key]
    info = json.loads((Path("../abcd") / key / "info.json").read_text())
    j, offset = partners[slot]
    source = SOURCES[j]
    if (
        info["source"]["sha256"] != SOURCES[i]["sha256"]
        or info["start"] != start
        or source["session"] != SOURCES[i]["session"]
        or source["date"] not in {"02_27_2026", "03_06_2026"}
    ):
        raise ValueError("Development pair mismatch")
    cal = json.loads((ROOT / source["calibration"]).read_text())
    if cal["annotation_file"].replace("/ ", "/") != source["video"] or cal["dist_coeffs"]:
        raise ValueError("Expected matching pinhole calibration")
    dest = OUT / f"{key}-{j}"
    dest.mkdir(exist_ok=True, parents=True)
    video = dest / "clip.mp4"
    if (dest / "input.jsonl").exists():
        return
    if not video.exists():
        encode(ROOT / source["video"], video, offset, info["duration"])
    times = pts(video)
    digest = sha(video)
    if abs(times[-1] - info["duration"]) > 0.2:
        raise ValueError("Incomplete partner")
    print(key, j, "encoded", len(times), flush=True)
    inputs = candidates(video, {"times": times, "video_sha256": digest}, dest / "candidates.json")
    save_track(dest, video, f"{key}-{j}", cal, digest, *inputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+")
    for job in parser.parse_args().jobs:
        name, slot = job.split("/")
        collect(name, int(slot))
