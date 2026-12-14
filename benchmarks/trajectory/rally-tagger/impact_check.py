"""Pair March stereo checks across frozen, retrained and native-motion tracks."""

import json
import math

import numpy as np

from adapt_score import camera, raw_path
from impact_peaks import DEST
from reproject import write
from score import read_rows
from stereo_audit import path_for, replace
from wasb_adapt import AUDIT, CHECK, OUT, REVIEW, load, video_row


def proxy(key, row, hard):
    if key not in CHECK:
        raise ValueError("March checks only")
    labels = {int(i): p for i, p in load(AUDIT / "full" / f"{key}-proxy.json")[0].items()}
    pair = load(OUT / "replay-240" / f"{key}.json")
    paths = {}
    for arm, cache in {**pair, "hard": hard}.items():
        paths[arm] = raw_path(row, cache)
        paths[arm + "_available"] = {
            i: min(cache["blobs"][i], key=lambda p, q=q: math.dist(p[:2], q))[:2]
            for i, q in labels.items()
            if cache["blobs"][i]
        }
    for r in (
        r
        for folder in ("rank", "native", "fusion", "fast")
        for r in read_rows(DEST / folder / f"{key}.jsonl")
    ):
        if r["video_sha256"] != row["video_sha256"]:
            raise ValueError("Wrong source")
        paths[r["id"].split("-", 1)[1]] = path_for(r)
    report = {}
    for name, path in paths.items():
        errors = np.array(
            [math.dist(path[i], q) if i in path else np.inf for i, q in labels.items()]
        )
        if name == "pinned":
            baseline = errors <= 12
        report[name] = {
            "supported": len(errors),
            "within8": int((errors <= 8).sum()),
            "within12": int((errors <= 12).sum()),
            "within20": int((errors <= 20).sum()),
            "gain": int((~baseline & (errors <= 12)).sum()),
            "loss": int((baseline & (errors > 12)).sum()),
        }
    return report


def run():
    folder = DEST / "hard"
    report = {}
    tracks = []
    for key in CHECK + REVIEW:
        _, row = video_row(key)
        hard = load(folder / f"{key}.json")["hard"]
        if key in CHECK:
            report[key] = proxy(key, row, hard)
            (folder / "proxy.json").write_text(json.dumps(report, indent=2))
        else:
            path = raw_path(row, hard)
            lens = camera(key, row)
            fixed = lens.path(path) if lens and lens.d.size else path
            tracks.append(dict(replace(row, fixed), id=key + "-hard"))
    write(folder / "tracks.jsonl", tracks)


if __name__ == "__main__":
    run()
