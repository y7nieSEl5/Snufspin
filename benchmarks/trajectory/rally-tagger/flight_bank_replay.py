"""Reproduce the post-review flight selection experiment from staged caches."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from competitive_replay import score
from flight_bank import detect
from lens import Lens
from near_serve import extend


def read(p):
    return json.loads(p.read_text())


def replay(folder, k, old, ref, motion):
    batch = k.startswith("d")
    track = read(folder / ("contact.jsonl" if batch else "tr.json"))
    pose = read(folder / (f"{k}-30.jsonl" if batch else "pose.json"))
    cal = folder / "cal.json"
    lens = (
        Lens.from_calibration(read(cal), track["camera"]["image_size_px"])
        if cal.exists()
        else None
    )
    caches = [
        read(folder / (name + ".json")) for name in ("candidates", "zoom", "peaks")
    ]
    with np.load(motion / f"{k}-pixels.npz") as z:
        pixels = dict(z)
    previous = {"id": k, "video_sha256": track["video_sha256"], "hits_s": old}
    prior = extend(track, previous, caches, pose, lens)
    result = detect(track, prior, caches, pose, lens, pixels)
    scores = {
        "competitive": score(ref, old),
        "near": score(ref, prior["hits_s"]),
        "local": score(ref, result["hits_s"]),
    }
    return {"result": result, "scores": scores}


def batch_d(root):
    frozen = root / "frozen.json"
    review = read(root / "review-33/session.json")
    if (
        review["revision"] != 33
        or hashlib.sha256(frozen.read_bytes()).hexdigest()
        != "58d8e5a5780c9d3a21fc31abde1323e2efefc593486b7cf4ec555757fff43a2a"
    ):
        raise ValueError("Expected the frozen batch D and review revision 33")
    rows = {}
    for k, row in read(frozen).items():
        folder = root / "raw" / k
        clip = review["clips"][k]
        meta = read(root / "preview" / (k + ".json"))
        if not clip["done"] or any(m["kind"] != "hit" for m in clip["marks"]):
            raise ValueError("Expected completed D hit marks")
        if (
            not review["videos"][k]
            == meta["video_sha256"]
            == row["video_sha256"]
            == read(folder / "contact.jsonl")["video_sha256"]
        ):
            raise ValueError("Different review video")
        old = [r["time_s"] for r in row["competitive"]]
        ref = {
            "truth": [meta["times"][m["frame"]] for m in clip["marks"]],
            "approx_s": [],
            "unknown_s": [],
        }
        rows[k] = replay(folder, k, old, ref, folder)
    return rows


def earlier(root, competitive, controls):
    rows = {}
    for k, row in read(competitive).items():
        folder = root / "data" / k
        motion = root.parent / "rv" / "clips" / k if k[0] in "ubc" else controls
        rows[k] = replay(folder, k, row["hits_s"], read(folder / "ref.json"), motion)
        expected = row["scores"]["near"]
        if any(
            expected[key] != v for key, v in rows[k]["scores"]["competitive"].items()
        ):
            raise ValueError(f"Different control for {k}")
    return rows


def report(label, rows):
    for stage in ("competitive", "near", "local"):
        tally = Counter()
        for r in rows:
            tally.update(
                {k: v for k, v in r["scores"][stage].items() if isinstance(v, int)}
            )
        print(label, stage, dict(tally), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("batch", "output", "--pairs", "--competitive", "--controls"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    extra = (args.pairs, args.competitive, args.controls)
    if any(extra) and not all(extra):
        p.error("Supply --pairs, --competitive and --controls together")
    results = batch_d(args.batch)
    report("D primary", [results[k] for k in ("d1", "d2", "d4")])
    report("D3", [results["d3"]])
    report("D all", results.values())
    if all(extra):
        rows = earlier(*extra)
        report("Development", [r for k, r in rows.items() if k[0] in "ubc"])
        report("Controls", [r for k, r in rows.items() if k[0] in "ptv"])
        results.update(rows)
    with args.output.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
