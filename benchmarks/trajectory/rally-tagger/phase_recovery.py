"""Evaluate measured point recovery separately from downstream event quality."""

import json
import sys
from pathlib import Path

import numpy as np

from phase_model import observations, recover, with_pixels
from phase_replay import dataset
from phase_restart import restart


def audit(tr, enhanced, cache, hits):
    t = np.asarray(tr["frame_times_s"])
    ref = observations(tr)
    visible = np.isfinite(ref[:, 0])
    masked = ref.copy()
    masked[np.arange(len(t)) % 37 < 6] = np.nan
    est = recover(t, masked, cache["points"])
    hidden = visible & np.isnan(masked[:, 0])
    found = hidden & np.isfinite(est[:, 0])
    diff = np.linalg.norm(est[found] - ref[found], axis=1)
    actual = observations(enhanced)
    if not np.array_equal(actual[visible], ref[visible]):
        raise ValueError("Changed measurements")
    extra = np.isfinite(actual[:, 0]) & ~visible
    near = [np.abs(t - u) <= 0.10 for u in hits]
    sparse = [mask for mask in near if sum(visible[mask]) < 2]
    return {
        "original": int(visible.sum()),
        "added": int(extra.sum()),
        "masked": int(hidden.sum()),
        "returned": int(found.sum()),
        "within12": int((diff <= 12).sum()),
        "sparse": len(sparse),
        "sparse_to_two": sum(int(np.isfinite(actual[m, 0]).sum() >= 2) for m in sparse),
        "enriched": sum(int(extra[m].any()) for m in near),
    }


if __name__ == "__main__":
    root, dest = map(Path, sys.argv[1:])
    _, rows = dataset(root)
    report = {}
    with (
        (dest / "paired.jsonl").open("x") as stream,
        (dest / "restart.jsonl").open("x") as restarts,
    ):
        for k, r in rows.items():
            tr = r["track"]
            with np.load(dest / f"{k}-pixels.npz") as cache:
                enhanced = with_pixels(tr, cache)
                alternative = restart(enhanced, r["dense"], cache["points"])
                print(json.dumps(alternative, allow_nan=False), file=restarts)
                report[k] = audit(tr, enhanced, cache, r["truth"])
            for prefix, track in [("old", tr), ("new", enhanced)]:
                print(json.dumps(dict(track, id=prefix + "-" + k), allow_nan=False), file=stream)
            print(k, report[k], flush=True)
    (dest / "recovery.json").write_text(json.dumps(report, indent=2) + "\n")
