"""Frozen v5b-real ablation on reviewed single-ball clips, without editing video."""

import argparse
import json
from pathlib import Path

import numpy as np

from activity_eval import suites
from detect_contacts import select
from frame_score import peaks
from fresh_batch import PLAN, ROOT, SOURCES
from lens import Lens
from motion_support import recover
from reproject import write
from score import index, read_rows
from stereo_audit import load, path_for, replace
from stereo_batch import OUT
from stereo_peaks import GROUPS
from stereo_score import matches, summarize
from track_paths import associate
from tracklet_trial import moving_candidates


def variants(row, folder, extra):
    key = row["id"]
    size = row["camera"]["image_size_px"]
    times = row["frame_times_s"]
    cal = load(ROOT / SOURCES[PLAN[key][0]]["calibration"])
    lens = Lens.from_calibration(cal, size)

    def checked(path, field):
        d = load(path)
        if d["video_sha256"] != row["video_sha256"] or len(d[field]) != len(times):
            raise ValueError("Cache mismatch")
        return d

    cache = checked(folder / key / "candidates.json", "blobs")
    raw = cache["blobs"]
    prior = {int(i): p for i, p in cache["selected"].items()}
    path = associate(times, raw, prior, size)

    def make(name, points):
        projected = lens.path(points) if lens.d.size else points
        return dict(replace(row, projected), id=f"{key}-{name}")

    if make("original", path)["samples"] != row["samples"]:
        raise ValueError("Diverged from frozen path")
    yield make("original", path)
    yield make("greedy", prior)
    yield make("association", recover(times, path, raw, True))
    if extra:
        weak = checked(OUT / f"{key}-peaks.json", "weak")["weak"]
        for name, extend in [("bridge", False), ("extend", True)]:
            yield make(name, recover(times, path, weak, extend))
    if key.startswith("v"):
        second = checked(folder / key / "spacing2.json", "blobs")
        if second["spacing"] != 2:
            raise ValueError("Wrong input spacing")
        both = [a + b for a, b in zip(raw, second["blobs"], strict=True)]
        yield make(
            "spacing2",
            associate(
                times, second["blobs"], {int(i): p for i, p in second["selected"].items()}, size
            ),
        )
        yield make("dual", associate(times, both, prior, size))
        yield make(
            "dual_filter", associate(times, moving_candidates(times, both, size), prior, size)
        )
        yield make("rescue", recover(times, path, second["blobs"], True))


def historical(dest):
    dest.mkdir()
    inputs = []
    for row in read_rows(Path("../validation/regression/original/tracks.jsonl")):
        key = row["id"]
        cache = load(Path("../weak") / f"{key}.json")
        if cache["video_sha256"] != row["video_sha256"]:
            raise ValueError("Mismatched historical video")
        inputs.append(dict(row, id=key + "-original"))
        for name, mode in (("bridge", False), ("extend", True)):
            new = recover(row["frame_times_s"], path_for(row), cache["weak"], mode)
            inputs.append(dict(replace(row, new), id=key + "-" + name))
    write(dest / "inputs.jsonl", inputs)


def prepare(dest, extra):
    dest.mkdir()

    def generate():
        for folder, keys in GROUPS.values():
            rows = index(read_rows(folder / "reference/tracks.jsonl"))
            for k in keys:
                for variant in variants(rows[k], folder, extra):
                    print(variant["id"], len(variant["samples"]), flush=True)
                    yield variant

    write(dest / "inputs.jsonl", generate())


def valid(t, ref):
    return not any(a <= t < b for a, b in ref["unknown_s"]) and all(
        abs(t - u) > 0.1 for u in ref["approx_s"]
    )


def agree(first, second):
    # Keep a single strong contact. For weaker proposals require two paths
    # within 100 ms. Use the stronger peak's timing and the existing 180 ms NMS.
    proposals = []
    for a, b in ((first, second), (second, first)):
        other = peaks(b, 0, 0.35)
        for t, p in peaks(a, 0, 0.45):
            if p >= 0.65 or any(abs(t - u) <= 0.1 for u, _ in other):
                proposals.append((p, t))
    accepted = []
    for _, t in sorted(proposals, reverse=True):
        if all(abs(t - s) >= 0.18 for s in accepted):
            accepted.append(t)
    return sorted(accepted)


def compare(dest, output=None):
    frames = index(read_rows(dest / "pred/frames.jsonl"))
    report = {}
    for suite, base, labels, guard, keys in suites(Path("..")):
        if (keys[0] + "-original") not in frames:
            continue
        model_dir = base / "combined" if guard else Path("../feedback")
        raw = index(read_rows(model_dir / "v5b-real/B/frames.jsonl"))
        prior = index(read_rows(base / "combined/detected/events.jsonl"))
        v3 = index(read_rows(model_dir / "ball/B/events.jsonl"))
        tracks = index(read_rows(base / "tracks.jsonl"))
        truth = {k: [t for t in labels[k]["hits_s"] if valid(t, labels[k])] for k in keys}
        link = base.parent / ("link" if suite == "tripod" else "1-link")
        if not guard:
            link = base.parent / "linked"
        linked = index(read_rows(link / "combined/v5b-real/B/frames.jsonl"))
        arms = {}
        bounce_truth = {}
        bounces = {}
        for key in keys:
            if labels[key]["video_sha256"] != tracks[key]["video_sha256"]:
                raise ValueError("Wrong review")
            ref = frames[key + "-original"]
            if not np.allclose(
                ref["frame_times_s"], raw[key]["frame_times_s"], atol=0.0001, rtol=0
            ):
                raise ValueError("Clock mismatch")
            if peaks(ref, 0, 0.55) != peaks(raw[key], 0, 0.55):
                baseline = [t for t, _ in peaks(raw[key], 0, 0.55)]
                if baseline != [t for t, _ in peaks(ref, 0, 0.55)]:
                    raise ValueError("Baseline hit mismatch")
            signals = {
                name.split("-", 1)[1]: v for name, v in frames.items() if name.startswith(key + "-")
            }
            signals["linked"] = linked[key]
            if linked[key]["frame_times_s"] != ref["frame_times_s"]:
                raise ValueError("Link clock mismatch")
            # Fixed late fusion keeps time on the same clock and discounts isolated peaks.
            if "spacing2" in signals:
                for arm in ["spacing2", "dual_filter"]:
                    avg = (np.asarray(ref["probabilities"]) + signals[arm]["probabilities"]) / 2
                    signals[f"mean_{arm}"] = dict(ref, probabilities=avg.tolist())
            if "extend" in signals:
                avg = (
                    np.asarray(signals["bridge"]["probabilities"])
                    + signals["extend"]["probabilities"]
                ) / 2
                signals["mean_weak"] = dict(ref, probabilities=avg.tolist())
            events = [e for e in labels[key].get("events", []) if e["kind"] == "bounce"]
            mask = dict(labels[key], approx_s=[e["time_s"] for e in events if e.get("uncertain")])
            bounce_truth[key] = [e["time_s"] for e in events if valid(e["time_s"], mask)]
            for arm, signal in signals.items():
                bounces.setdefault(arm, {})[key] = [
                    t for t, _ in peaks(signal, 1, 0.55) if valid(t, mask)
                ]
                arms.setdefault(arm, {})[key] = [
                    t for t, _ in peaks(signal, 0, 0.55) if valid(t, labels[key])
                ]
            if "extend" in signals:
                arms.setdefault("weak_linked", {})[key] = [
                    t for t in agree(signals["extend"], linked[key]) if valid(t, labels[key])
                ]
            old = [e["time_s"] for e in v3[key]["hits"]]
            # Apply the frozen Combined decision rule with the same v3 peaks.
            for arm in (
                "original",
                "bridge",
                "extend",
                "mean_weak",
                "dual",
                "mean_dual_filter",
                "rescue",
            ):
                if arm not in signals:
                    continue
                accepted, _ = select(key, old, signals[arm])
                arms.setdefault(f"fusion_{arm}", {})[key] = [
                    p["time_s"] for p in accepted if valid(p["time_s"], labels[key])
                ]
            # A high score in either path or moderate peaks in both paths.
            for arm in ("linked", "dual_filter"):
                if arm in signals:
                    arms.setdefault("agree_" + arm, {})[key] = [
                        t for t in agree(ref, signals[arm]) if valid(t, labels[key])
                    ]
            arms.setdefault("combined", {})[key] = [
                e["time_s"] for e in prior[key]["hits"] if valid(e["time_s"], labels[key])
            ]
            arms.setdefault("lower", {})[key] = [
                t for t, _ in peaks(ref, 0, 0.35) if valid(t, labels[key])
            ]
        if arms["combined"] != arms["fusion_original"]:
            raise ValueError("Combined replay mismatch")
        scores = summarize(truth, arms)
        recovered = {}
        for name, clips in arms.items():
            recovered[name] = {
                (k, i)
                for k in keys
                for i in matches(truth[k], clips[k]) - matches(truth[k], arms["original"][k])
            }
        changes = [
            s
            for s in recovered
            if s not in ("lower", "combined", "weak_linked")
            and not s.startswith(("mean_", "fusion_", "agree_"))
        ]
        by_input = set().union(*(recovered[s] for s in changes))
        by_decision = recovered["lower"] | recovered["combined"]
        misses = scores["original"]["total"] - scores["original"]["matched"]
        overlap = {
            "track_only": len(by_input - by_decision),
            "decision_only": len(by_decision - by_input),
            "both": len(by_input & by_decision),
            "unresolved": misses - len(by_input | by_decision),
        }
        # Exclusive counts relative to base. Allow overlapping explanations.
        same = {"association", "greedy", "linked"} & recovered.keys()
        by_association = set().union(*(recovered[s] for s in same))
        by_detection = set().union(*(recovered[s] for s in changes if s not in same))
        overlap["association"] = len(by_association)
        overlap["association_exclusive"] = len(by_association - by_decision - by_detection)
        overlap["extra_exclusive"] = len(by_detection - by_decision - by_association)
        overlap["extra_candidates"] = len(by_detection)
        overlap["two_or_more"] = len((by_association & by_detection) | (by_input & by_decision))
        overlap["lower_only_test"] = len(recovered["lower"])
        overlap["combined_only_test"] = len(recovered["combined"])
        print(suite, overlap)
        for name, s in scores.items():
            print(name, *s.values())
        report[suite] = {
            "hits": scores,
            "recovery": overlap,
            "bounces": summarize(bounce_truth, bounces) if guard else {},
        }
    if not report:
        raise ValueError("No matching audit rows")
    with (output or dest / "reviewed-results.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "score", "historical"])
    parser.add_argument("dest", type=Path)
    parser.add_argument("--weak", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "historical":
        historical(args.dest)
    elif args.action == "prepare":
        prepare(args.dest, args.weak)
    else:
        compare(args.dest, args.output)
