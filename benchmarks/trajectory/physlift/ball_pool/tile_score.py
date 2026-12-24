"""Compare fixed detector policies at identical reviewed and off-contact windows."""

import csv
import json
from collections import Counter
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from audit import read, cases
from legs import propose
from tiles import merge

GRIDS = {
    "2x2": range(4),
    "3x3": range(4, 13),
    "all": range(13),
    "roi": range(13, 16),
    "gap": range(13, 16),
}
SPACING = ("1", "2", "both", "unique")


def load_clip(k):
    cache = read(Path(k + ".windows.json"))
    folder = Path("data") / k
    pools = [read(folder / (n + ".json")) for n in ("candidates", "zoom", "peaks")]
    assert all(p["video_sha256"] == cache["sha"] for p in pools)
    cache["wasb"] = [
        a + b + c
        for a, b, c in zip(
            pools[0]["blobs"], pools[1]["blobs"], pools[2]["weak"], strict=True
        )
    ]
    cache["full"] = pools[0]["blobs"]
    return cache


def cloud(d, i, grid, spacing, floor):
    if grid == "cached":
        return d["wasb"][i], 0
    if grid == "gap" and d["full"][i]:
        return [], 0
    tiles = GRIDS[grid]
    rec = d["records"][str(i)]
    modes = ["1", "2"] if spacing == "both" else [spacing]
    if spacing == "unique" and "unique" not in rec:
        modes = ["1"]
    pts = [
        p for mode in modes for j in tiles for p in rec[mode][str(j)] if p[2] >= floor
    ]
    return merge(pts), len(modes) * len(tiles)


def line(leg, times):
    clock = np.array([times[i] for i in leg])
    if min(abs(clock)) > 0.1:
        return None
    a = np.stack([np.ones(len(clock)), clock], axis=1)
    return np.linalg.lstsq(a, np.array(list(leg.values())), rcond=None)[0]


def compatible(a, b):
    if a is None or b is None:
        return False
    v = a[1] - b[1]
    if np.linalg.norm(v) < 240:
        return False
    p = b[0] - a[0]
    t = (p @ v) / (v @ v)
    return bool(abs(t) <= 0.05 and np.linalg.norm(p - t * v) <= 16)


def score_window(d, s, labels, grid, spacing, floor):
    t = np.array(d["ts"])
    center = s["center"]
    ids = s["ids"]
    dt = t - t[center]
    counts = Counter()
    counts["frames"] = len(ids)
    counts["seconds"] = t[ids[-1]] - t[ids[0]] + np.median(np.diff(t[ids]))
    measurements = {}
    for i in ids:
        j = d["reps"][i] if spacing == "unique" else i
        if j not in measurements:
            points, cost = cloud(d, j, grid, spacing, floor)
            measurements[j] = np.asarray(points, float).reshape(-1, 3)
            counts["triplets"] += cost
            counts["points"] += len(points)
        if i in labels:
            hit = bool(
                np.any(np.linalg.norm(measurements[j][:, :2] - labels[i], axis=1) <= 12)
            )
            counts["visible"] += 1
            counts["found"] += int(hit)
            counts["center"] += int(hit and i == center)
            base = any(
                np.linalg.norm(np.subtract(p[:2], labels[i])) <= 12
                for p in d["wasb"][i]
            )
            counts["added"] += int(hit and not base)
    retained = []
    lines = []
    for sign in (-1, 1):
        use = sorted(j for j in measurements if sign * (j - center) > 0 and j in ids)
        legs = propose(dt[use], [measurements[j] for j in use])
        lines.append([line(leg, dt[use]) for leg in legs])
        counts["segments"] += len(legs)

        def ok(leg):
            n = sum(
                use[j] in labels
                and np.linalg.norm(np.subtract(p, labels[use[j]])) <= 12
                for j, p in leg.items()
            )
            return n >= 3 and 2 * n >= len(leg)

        retained.append(any(ok(leg) for leg in legs))
    counts["sides"] = sum(retained)
    counts["both"] = int(all(retained))
    counts["pairs"] = sum(compatible(a, b) for a in lines[0] for b in lines[1])
    counts["fires"] = int(counts["pairs"] > 0)
    return counts


def evaluate(job):
    grid, spacing, floor = job
    pos, neg = Counter(), Counter()
    details = {}
    for k, d in clips.items():
        for s in d["specs"]:
            stats = score_window(d, s, truth.get(s["key"], {}), grid, spacing, floor)
            details[s["key"]] = dict(stats)
            (pos if s["miss"] else neg).update(stats)
    row = dict(
        grid=grid,
        spacing=spacing,
        floor=floor,
        found=pos["found"],
        center=pos["center"],
        added=pos["added"],
        sides=pos["sides"],
        both=pos["both"],
        cost=round(
            (pos["triplets"] + neg["triplets"]) / (pos["frames"] + neg["frames"]), 3
        ),
        points=round(neg["points"] / neg["frames"], 2),
        segments=neg["segments"],
        pairs=neg["pairs"],
        fires=neg["fires"],
        seconds=round(float(neg["seconds"]), 3),
        seg_min=round(60 * neg["segments"] / neg["seconds"], 1),
        pair_min=round(60 * neg["pairs"] / neg["seconds"], 1),
    )
    assert pos["visible"] == 178
    return row, details


if __name__ == "__main__":
    truth = {
        name: {
            int(r["frame"]): np.array([float(r["x"]), float(r["y"])])
            for r in rows
            if r["status"] == "visible"
        }
        for name, rows in cases().items()
    }
    clips = {k: load_clip(k) for k in sorted({name.split("-")[0] for name in truth})}
    jobs = [("cached", "1", 0)] + [
        (g, s, f) for g in GRIDS for s in SPACING for f in (0.05, 0.15, 0.25)
    ]
    with Pool(10) as pool:
        results = pool.map(evaluate, jobs, chunksize=1)
    assert results[0][0]["found"] == 55
    with open("ablation.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0][0]))
        writer.writeheader()
        writer.writerows(r for r, _ in results)
    Path("windows.json").write_text(json.dumps(results))
