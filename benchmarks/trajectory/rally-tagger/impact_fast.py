"""Limit motion hypotheses to bound the offline association cost."""

import argparse

from adapt_score import cache_for, camera
from impact_motion import read
from impact_peaks import DEST
from impact_transit import proposals
from motion_support import recover
from reproject import write
from stereo_audit import replace
from track_paths import associate
from wasb_adapt import CHECK, REVIEW, video_row

FOLDER = DEST / "fast"


def paths(row, cache, motion):
    t = row["frame_times_s"]
    size = row["camera"]["image_size_px"]
    raw = proposals(t, cache["blobs"], motion)
    weak = [a + b for a, b in zip(cache["weak"], cache["blobs"], strict=True)]
    for name, threshold in [("fast", 0.0), ("clean", 1.9)]:
        eligible = [
            sorted((p for p in f if p[2] >= threshold), key=lambda v: -v[2])[:2] for f in raw
        ]
        prior = {i: f[0][:2] for i, f in enumerate(eligible) if f}
        track = associate(t, eligible, prior, size)
        yield name, recover(t, track, weak, True)


def assemble(key):
    _, row = video_row(key)
    lens = camera(key, row)
    records = []
    for name, path in paths(row, cache_for(key), read(row)):
        fixed = lens.path(path) if lens and lens.d.size else path
        records.append(dict(replace(row, fixed), id=key + "-" + name))
    print(key, [len(r["samples"]) for r in records], flush=True)
    write(FOLDER / f"{key}.jsonl", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys", nargs="+", choices=REVIEW + CHECK)
    a = p.parse_args()
    FOLDER.mkdir(exist_ok=True)
    for k in a.keys:
        assemble(k)
