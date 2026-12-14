"""Motion-only stereo ranker and conservative fusion with detector-backed trajectories."""

import argparse

import torch

from adapt_score import camera
from impact_peaks import DEST
from impact_rank import ROOT, candidates, load_net, scores, train
from motion_support import recover
from reproject import write
from score import read_rows
from stereo_audit import path_for, replace
from track_paths import associate
from wasb_adapt import CHECK, REVIEW

FOLDER = DEST / "native"


def variants(row, cache, raw):
    size = row["camera"]["image_size_px"]
    times = row["frame_times_s"]
    weak = [a + b + c for a, b, c in zip(raw, cache["weak"], cache["blobs"], strict=True)]
    for cutoff in (0.15, 0.5, 0.85):
        strong = [[v for v in frame if v[2] >= cutoff][:2] for frame in raw]
        prior = {i: f[0][:2] for i, f in enumerate(strong) if f}
        path = associate(times, strong, prior, size)
        yield f"m{int(100 * cutoff)}", recover(times, path, weak, True)
        if cutoff == 0.5:
            yield "plain", path


def assemble(net, key):
    row, cache, pts = candidates(key, True)
    lens = camera(key, row)
    raw = scores(net, *pts)
    ranked = next(r for r in read_rows(ROOT / f"{key}.jsonl") if r["id"] == key + "-rx50")
    if (
        ranked["video_sha256"] != row["video_sha256"]
        or ranked["frame_times_s"] != row["frame_times_s"]
    ):
        raise ValueError("Wrong detector path")
    base = path_for(ranked)
    records = []
    for name, path in variants(row, cache, raw):
        fixed = lens.path(path) if lens and lens.d.size else path
        records.append(dict(replace(row, fixed), id=key + "-" + name))
        if name in ("m50", "m85"):
            merged = fixed | base
            records.append(dict(replace(row, merged), id=key + "-union" + name[1:]))
    print(key, [len(r["samples"]) for r in records], flush=True)
    write(FOLDER / f"{key}.jsonl", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "assemble"))
    p.add_argument("--keys", nargs="+", choices=CHECK + REVIEW)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.action == "train":
        train(True)
    else:
        net = load_net(FOLDER)
        for k in a.keys or CHECK + REVIEW:
            assemble(net, k)
