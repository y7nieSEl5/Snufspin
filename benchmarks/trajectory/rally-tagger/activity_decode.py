"""Post-review ablations. Keep output on the original clock and never edit video."""

import argparse
import json
from pathlib import Path

import numpy as np

from activity_model import HZ, features, propose
from retention import complement
from score import index, merge_ranges, read_rows
from video_integrity import protect


def rolling(values, seconds):
    radius = int(HZ * seconds / 2)
    grid = np.arange(len(values))
    left = np.maximum(grid - radius, 0)
    right = np.minimum(grid + radius + 1, len(values))
    total = np.r_[0, np.cumsum(values)]
    return (total[right] - total[left]) / (right - left)


def protect_motion(plan, cue):
    if cue is None:
        return plan
    if plan["video_sha256"] != cue["video_sha256"] or plan["id"] != cue["id"]:
        raise ValueError("Motion source mismatch")
    # A fast player movement can veto a proposed edit, never request one.
    return protect(plan, [[t - 1.25, t + 1.25] for t in cue["motion_s"]])


def decode(row, frame, events, pred, quiet, method, linked=None):
    """Compare flight occupancy alone, model alone, and their agreement."""
    if row["video_sha256"] != pred["video_sha256"] or row["id"] != pred["id"]:
        raise ValueError("Activity source mismatch")
    if row["video_sha256"] != quiet["video_sha256"] or row["id"] != quiet["id"]:
        raise ValueError("Quiet reference mismatch")
    x, end = features(row, frame)
    live = rolling(pred["live"], 2)
    # Require both motion and consecutive samples. A tracker latched to
    # stationary clutter can have many observations but very little flight.
    flight = rolling(x[:, 0] * (x[:, 3] > 0.5) * (x[:, 1] > 0.5), 2)
    if len(flight) != len(live) or abs(end - pred["duration_s"]) > 1e-4:
        raise ValueError("Activity clock mismatch")
    credible = np.array([e["time_s"] for e in events["hits"]])
    if method == "model":
        keep = live >= 0.5
    elif method in ("flight", "flight-guarded"):
        keep = flight >= 0.35
    elif method in ("agreement", "guarded"):
        keep = (flight >= 0.35) | (live >= 0.5)
    else:
        raise ValueError("Unknown method")
    # Require sustained track support in the clip before trusting low motion.
    # This abstention leaves the frozen quiet policy intact on sparse clips.
    reliable = (flight > 0.55).sum() >= 5 * HZ and len(credible) >= 2
    if method in ("guarded", "flight-guarded"):
        if (
            not linked
            or linked["id"] != row["id"]
            or linked["video_sha256"] != row["video_sha256"]
            or linked["frame_times_s"] != row["frame_times_s"]
        ):
            raise ValueError("Missing or unmatched second path")
        # If the alternate path discards most observations, low motion
        # can reflect a failed association. Require it to corroborate the clip.
        reliable = reliable and len(linked["samples"]) >= 0.5 * len(row["samples"])
    result = propose(
        dict(pred, live=keep.astype(float).tolist()),
        events,
        quiet["stalled_s"],
        threshold=0.5,
        margin=2.5 if method in ("guarded", "flight-guarded") else 1.5,
    )
    extra = (
        []
        if not reliable
        else [[a, b] for a, b in result["remove_s"] if credible.min() < a < b < credible.max()]
    )
    cuts = merge_ranges(quiet["remove_s"] + extra)
    return dict(
        pred,
        hits_s=credible.tolist(),
        remove_s=cuts,
        keep_s=list(complement(cuts, end)),
        reliable=bool(reliable),
    )


def audit(dest, folders, with_pose):
    from activity_eval import compare, suites

    results = {}
    for suite, base, labels, guard, keys in suites(Path("..")):
        if guard is None:
            # Older regression runs have no freeze masks. Retain for diagnosis.
            folder = base.parent
            paths = Path("../feedback/v5b-real/B")
        else:
            folder = base.parent
            paths = base / "combined/v5b-real/B"
        tracks = index(read_rows(base / "tracks.jsonl"))
        frames = index(read_rows(paths / "frames.jsonl"))
        hits = index(read_rows(base / "combined/detected/events.jsonl"))
        if guard:
            guards = index(read_rows(guard))
            linked = folder / ("link" if suite == "tripod" else "1-link")
        else:
            guards = {k: {"stalled_s": []} for k in tracks}
            linked = folder / "linked"
        from quiet_intervals import load, quiet_core

        _, first = load(base)
        other, second = load(linked)
        quiet = {}
        for k, r in tracks.items():
            stalls = guards[k]["stalled_s"]
            quiet[k] = dict(quiet_core(r, other[k], first[k], second[k], stalls), stalled_s=stalls)
        poses = {}
        if with_pose and guard:
            poses = index(
                read_rows(Path("motion-tripod.jsonl" if suite == "tripod" else "motion-val.jsonl"))
            )
            if poses.keys() != tracks.keys():
                raise ValueError("Incomplete motion inventory")
        results[suite] = {}

        def score(name, rows, labels=labels, keys=keys, suite=suite):
            s = compare(rows, labels, keys)
            s["multi_s"] = sum(
                b - a for k in ("p1", "v3") if k in rows for a, b in rows[k]["remove_s"]
            )
            results[suite][name] = s
            v = s["active"]
            print(
                suite,
                name,
                *(
                    round(float(q), 3)
                    for q in (
                        v["dead_removed"],
                        v["removed_live_s"],
                        v["removed_hits"],
                        v["whole_lost"],
                        v["split"],
                        s["multi_s"],
                    )
                ),
            )

        for name in ("binary", "activity", "binary-joint-real", "joint-real"):
            runs = [index(read_rows(path / f"{suite}-{name}.jsonl")) for path in folders]
            preds = {
                k: dict(runs[0][k], live=np.mean([r[k]["live"] for r in runs], axis=0).tolist())
                for k in tracks
            }
            if name == "binary":
                score("quiet", {k: dict(preds[k], **quiet[k]) for k in tracks})
            for method in ("flight", "flight-guarded", "model", "agreement", "guarded"):
                if method.startswith("flight") and name != "binary":
                    continue
                rows = {
                    k: decode(r, frames[k], hits[k], preds[k], quiet[k], method, other[k])
                    for k, r in tracks.items()
                }
                tag = method if method.startswith("flight") else name + "-" + method
                score(tag, rows)
                if poses:
                    score(tag + "-pose", {k: protect_motion(r, poses[k]) for k, r in rows.items()})
        if poses:
            # A matched test of pose alone on the original conservative proposals.
            for path in folders:
                old = index(read_rows(path / f"{suite}-joint-real.jsonl"))
                score(path.name + "-old", old)
                score(path.name + "-veto", {k: protect_motion(r, poses[k]) for k, r in old.items()})
    with dest.open("x") as out:
        json.dump(results, out, allow_nan=False, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--with-pose", action="store_true")
    args = p.parse_args()
    audit(**vars(args))
