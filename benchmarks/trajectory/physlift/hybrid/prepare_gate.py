"""Materialize matched path inputs. Tripod labels are used only by the final scorer."""

import gzip
import json
from multiprocessing import Pool

import numpy as np

from data import LIVE, ROOT, TAG, labels, nearest, read, rows
from features import RATE, encode_path, synthetic


def sim(item):
    i, r = item
    grid, x = synthetic(r, np.random.default_rng(421 + i))
    hits, bounces = [
        [e["time_s"] for e in r["events"] if e["kind"] == k] for k in ("hit", "bounce")
    ]
    y = labels(grid, hits, bounces)
    return np.c_[x, y[:, :2]].astype(np.float16)


def save(key, blocks):
    np.save(key + "-sizes", np.array(list(map(len, blocks))))
    np.save(key, np.concatenate(blocks))
    print(key, len(blocks), sum(map(len, blocks)), flush=True)


def bodies(pose, r, t):
    body = None
    if pose:
        assert pose["video_sha256"] == r["video_sha256"]
        pt = np.array(pose["timestamps_s"])
        body = np.zeros((len(pt), 2, 4))
        for i, f in enumerate(pose["frames"]):
            for p in f["near"] + f["far"]:
                if p["visible"] and p.get("x_m") is not None:
                    l, a, b, c = p["box_xyxy_px"]
                    body[i, int(p["x_m"] > 11.885)] = [(l + b) / 2, c, c - a, 1]
        body = body[nearest(pt, t)]
    return body


def real(r, ref=None, pose=None):
    grid = (
        np.arange(int(np.ceil((2 * r["frame_times_s"][-1] - r["frame_times_s"][-2]) * RATE))) / RATE
    )
    t = np.array([s["time_s"] for s in r["samples"]])
    uv = np.array([s["pixel"] for s in r["samples"]])
    body = bodies(pose, r, t)
    x = encode_path(r["camera"], t, uv, grid, body)
    if ref:
        y = labels(grid, ref["truth"])
        for a, b in ref["unknown_s"]:
            y[(grid >= a) & (grid < b)] = -1
        for u in ref["approx_s"]:
            y[abs(grid - u) <= 0.1] = -1
    else:
        y = labels(grid, None)
        for j, kind in enumerate(("hit", "bounce")):
            events = [e for e in r["events"] if e["kind"] == kind]
            vals = labels(grid, [e["time_s"] for e in events if e.get("uncertain_s") is None])[:, 0]
            for a, b in r["coverage_s"].get(kind, []):
                use = (grid >= a) & (grid <= b)
                y[use, j] = vals[use]
            for e in events:
                if e.get("uncertain_s") is not None:
                    y[abs(grid - e["time_s"]) < 0.15, j] = -1
    return np.c_[x, y[:, :2]]


if __name__ == "__main__":
    refs = read(LIVE / "meta.json")["refs"]
    paths = {r["id"][:-5]: r for r in rows(LIVE / "live.jsonl") if r["id"].endswith("-base")}
    train = [real(r) for r in rows(TAG / "abcd/reviewed-final/train.jsonl")]
    with gzip.open(ROOT / "snufspin-attribution.EJmbtr/overnight/full.gz") as f:
        for q in map(json.loads, f):
            k = q["k"]
            if k not in refs or k.startswith("p"):
                continue
            z = real(paths[k], refs[k], q["pose"])
            if k.startswith("t"):
                np.save(k, z)
            else:
                train.append(z)
    assert len(train) == 28
    save("real", train)
    for r in rows(TAG / "tripod/batch/reference/tracks.jsonl"):
        if r["id"] in ("p2", "p3"):
            assert r["video_sha256"] == paths[r["id"]]["video_sha256"]
            np.save(r["id"], real(r, dict(truth=[], approx_s=[], unknown_s=[])))
    with Pool(8) as pool:
        blocks = list(
            pool.imap(sim, enumerate(rows(TAG / "auxrun/data/train.jsonl")), chunksize=16)
        )
    save("syn", blocks)
