"""Separate native motion's contribution in gaps from changes to existing points."""

import json
import math

from impact_peaks import DEST
from motion_support import anchors
from reproject import write
from score import index, read_rows
from stereo_audit import path_for, primary, replace
from wasb_adapt import AUDIT, CHECK, REVIEW, load

FOLDER = DEST / "ablation"


def variants(original, new):
    if any(original[k] != new[k] for k in ("frame_times_s", "video_sha256", "camera")):
        raise ValueError("Different inputs")
    before, after = path_for(original), path_for(new)
    strong = {i: before[i] for i in anchors(original["frame_times_s"], before)}
    return {
        "add": after | before,
        "reselect": {i: after.get(i, p) for i, p in before.items()},
        "drop": {i: before[i] for i in before.keys() & after.keys()},
        "preserve": after | strong,
    }


def run():
    FOLDER.mkdir(exist_ok=True)
    refs = index(
        r
        for name in ("weak", "history")
        for r in read_rows(AUDIT / name / "inputs.jsonl")
        if r["id"].endswith("-original")
    )
    report = {}
    for key in REVIEW + CHECK:
        chosen = next(
            r for r in read_rows(DEST / "fusion" / (key + ".jsonl")) if r["id"] == key + "-rev50"
        )
        original = primary(key)[0] if key in CHECK else refs[key + "-original"]
        paths = variants(original, chosen)
        if key in CHECK:
            labels = load(AUDIT / "full" / (key + "-proxy.json"))[0]
            report[key] = {
                name: sum(
                    int(i) in path and math.dist(path[int(i)], p) <= 12 for i, p in labels.items()
                )
                for name, path in paths.items()
            }
        else:
            write(
                FOLDER / (key + ".jsonl"),
                [
                    dict(replace(original, path), id=key + "-" + name)
                    for name, path in paths.items()
                ],
            )
    (FOLDER / "proxy.json").write_text(json.dumps(report))


if __name__ == "__main__":
    run()
