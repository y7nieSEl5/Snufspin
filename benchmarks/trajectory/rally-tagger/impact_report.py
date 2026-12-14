"""Collect aggregate counts only. Exclude images, trajectories, IDs of frames and timestamps."""

import json

import numpy as np

from impact_peaks import DEST, SHAPES, read
from wasb_adapt import AUDIT, CHECK, REVIEW, TRAIN, load, video_row


def scales():
    out = {}
    for key in CHECK + TRAIN + REVIEW:
        _, row = video_row(key)
        result = {}
        for w in SHAPES:
            peaks = read(DEST / f"{key}-{w}.npz", row)
            seen = np.zeros(len(peaks) + 2, bool)
            for j in range(3):
                seen[j : j + len(peaks)] |= (peaks[:, j, :, 2] >= 0.5).any(1)
            counts = {"frames": len(seen), "nonempty": int(seen.sum())}
            if key in CHECK:
                labels = load(AUDIT / "full" / f"{key}-proxy.json")[0]
                ids = np.array(list(map(int, labels)))
                xy = np.array(list(labels.values()))
                errors = np.full(len(ids), np.inf)
                for j in range(3):
                    valid = (ids >= j) & (ids - j < len(peaks))
                    p = peaks[ids[valid] - j, j]
                    dist = np.linalg.norm(xy[valid, None] - p[:, :, :2], axis=2)
                    errors[valid] = np.minimum(
                        errors[valid], np.where(p[:, :, 2] >= 0.5, dist, np.inf).min(1)
                    )
                counts["available12"] = int((errors <= 12).sum())
                counts["supported"] = len(ids)
            result[w] = counts
        out[key] = result
    return out


def run():
    result = {
        name: load(DEST / (name + ".json"))
        for name in (
            "sync",
            "hard/proxy",
            "ablation/proxy",
            "guard",
            "review",
            "external",
            "rank/activity",
            "native/activity",
            "fusion/activity",
        )
    }
    tables = {}
    for experiment in (
        "high-eval",
        "pilot2",
        "fast-eval",
        "native-eval",
        "hard-eval",
        "fusion-eval",
        "ablation-eval",
    ):
        data = load(DEST / (experiment + ".json"))
        for suite, d in data.items():
            group = tables.setdefault(suite, {})
            for arm, v in d["hits"].items():
                item = {**v, "recovered": sum(x[2] for x in d["paired"][arm].values())}
                if arm in group and group[arm] != item:
                    raise ValueError("Inconsistent experiment scores")
                group[arm] = item
    result["hits"] = tables
    final = load(DEST / "fusion-eval.json")
    result["paired"] = {
        k: {arm: d["paired"][arm] for arm in ("original", "rev50")} for k, d in final.items()
    }
    result["bounces"] = {
        k: {arm: d["bounces"][arm] for arm in ("original", "rev50")}
        for k, d in final.items()
        if d["bounces"]
    }
    pool = {}
    for name in sorted(set.intersection(*(set(d) for d in tables.values()))):
        totals = {
            k: sum(t[name][k] for t in tables.values())
            for k in ("total", "matched", "calls", "gain", "loss", "recovered")
        }
        totals["f1"] = round(2 * totals["matched"] / (totals["calls"] + totals["total"]), 4)
        pool[name] = totals
    result["pooled"] = pool
    result["scales"] = scales()
    return result


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
