"""Fixed operating point, ranking and guarded editing on reused reviewed clips."""

import argparse
import json
from pathlib import Path

import numpy as np

from activity_decode import decode
from activity_eval import compare, suites
from frame_score import peaks
from joint_frames import load_joint, predict, with_mass
from quiet_intervals import load, quiet_core
from score import index, match_pairs, read_rows


def evaluate(frames, labels, tracks, threshold=0.55):
    # Pooled hit AP uses all local maxima, one claim per reviewed contact.
    ranks = []
    count = matched = total = 0
    strong = np.zeros((2, 2), dtype=int)
    support = np.zeros((2, 2), dtype=int)
    for k, frame in frames.items():
        row = labels[k]

        def valid(t, row=row):
            return not any(a <= t < b for a, b in row["unknown_s"]) and all(
                abs(t - a) > 0.1 for a in row["approx_s"]
            )

        truth = [t for t in row["hits_s"] if valid(t)]
        candidates = [(t, p) for t, p in peaks(frame, 0, 0.0) if valid(t)]
        calls = [t for t, p in candidates if p >= threshold]
        pairs = match_pairs(truth, calls, 0.100)
        found = {i for i, j in pairs}
        obs = np.array([s["time_s"] for s in tracks[k]["samples"]])
        high = np.array([s["time_s"] for s in tracks[k]["samples"] if s.get("mass", 0) >= 4])
        for i, t in enumerate(truth):
            a, b, c = np.searchsorted(high, [t - 0.25, t, t + 0.25])
            strong[int(min(b - a, c - b) >= 3), int(i in found)] += 1
            a, b, c = np.searchsorted(obs, [t - 0.5, t, t + 0.5])
            support[int(min(b - a, c - b) >= 3), int(i in found)] += 1
        total += len(truth)
        count += len(calls)
        matched += len(pairs)
        remaining = set(truth)
        for t, p in sorted(candidates, key=lambda pair: -pair[1]):
            nearest = min(remaining, key=lambda u: (abs(t - u), u), default=float("inf"))
            correct = abs(t - nearest) <= 0.1
            if correct:
                remaining.remove(nearest)
            ranks.append((p, correct))
    hits = np.asarray([v for _, v in sorted(ranks, key=lambda pair: -pair[0])], dtype=int)
    ap = (hits * np.cumsum(hits) / np.arange(1, len(hits) + 1)).sum() / total
    return {
        "total": total,
        "calls": count,
        "matched": matched,
        "f1": 2 * matched / (total + count),
        "ap": float(ap),
        "support": support.tolist(),
        "strong": strong.tolist(),
    }


def models_for(arm, seeds):
    return [load_joint(f"{arm}-{seed}.pt") for seed in seeds]


def run(arms, seeds):
    from fresh_batch import PLAN, ROOT, SOURCES
    from lens import Lens

    report = {}
    for suite, base, labels, guard, keys in suites(Path("..")):
        orig = index(read_rows(base / "tracks.jsonl"))
        directory = base / "combined/v5b-real/B" if guard else Path("../feedback/v5b-real/B")
        frozen = index(read_rows(directory / "frames.jsonl"))
        calls = index(read_rows(base / "combined/detected/events.jsonl"))
        guards = index(read_rows(guard)) if guard else {}
        _, first = load(base)
        other, second = load(
            base.parent / (("link" if suite == "tripod" else "1-link") if guard else "linked")
        )
        tracks = {}
        quiet = {}
        for k in keys:
            r = orig[k]
            if r["video_sha256"] != labels[k]["video_sha256"] or (
                guard and guards[k]["video_sha256"] != r["video_sha256"]
            ):
                raise ValueError("Mismatched review")
            tracks[k] = r
            if guard:
                cal = json.loads((ROOT / SOURCES[PLAN[k][0]]["calibration"]).read_text())
                lens = Lens.from_calibration(cal, r["camera"]["image_size_px"])
                tracks[k] = with_mass(r, base.parent / k / "candidates.json", lens)
            stalls = guards[k]["stalled_s"] if guard else []
            quiet[k] = dict(quiet_core(r, other[k], first[k], second[k], stalls), stalled_s=stalls)
        out = {"v5b": evaluate({k: frozen[k] for k in keys}, labels, tracks)}
        for arm in arms:
            models = models_for(arm, seeds)
            for scored in [True, False] if guard and arm in ("base", "noise", "cal") else [True]:
                frames = {}
                rows = {}
                for k in keys:
                    r = tracks[k] if scored else orig[k]
                    frames[k], pred = predict(models, r)
                    # Keep the same Combined anchors, flight and quiet gates in every arm.
                    rows[k] = decode(r, frozen[k], calls[k], pred, quiet[k], "guarded", other[k])
                result = evaluate(frames, labels, tracks)
                if arm != "events":
                    active = compare(rows, labels, keys)["active"]
                    result.update(
                        {k: active[k] for k in ("dead_removed", "removed_live_s", "removed_hits")}
                    )
                out[arm if scored else arm + "_no_mass"] = result
        report[suite] = out
        for k, v in out.items():
            print(
                suite,
                k,
                v["matched"],
                v["calls"],
                round(v["f1"], 4),
                round(v["ap"], 4),
                v["strong"],
                v.get("dead_removed"),
                v.get("removed_live_s"),
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--arms", nargs="+", default=["base", "events", "mix", "noise", "cal"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[801, 802])
    args = parser.parse_args()
    report = run(args.arms, args.seeds)
    with args.dest.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
