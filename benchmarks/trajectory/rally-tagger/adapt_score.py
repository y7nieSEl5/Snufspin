"""Measure WASB adaptation, isolate unresolved contacts and test optional pose support."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from activity_eval import suites
from detect_contacts import select
from frame_score import peaks
from fresh_batch import PLAN, ROOT, SOURCES
from lens import Lens
from peak_trial import valid
from reproject import write
from score import index, match_pairs, read_rows
from stereo_audit import distances, replace
from stereo_score import summarize
from track_paths import associate
from wasb_adapt import AUDIT, CHECK, OUT, REVIEW, load, video_row


def camera(key, row):
    if key not in ("p2", "p3", "v4", "v5"):
        return None
    cal = load(ROOT / SOURCES[PLAN[key][0]]["calibration"])
    return Lens.from_calibration(cal, row["camera"]["image_size_px"])


def cache_for(key):
    if key in ("p2", "p3", "v4", "v5"):
        base = Path("../tripod/batch" if key.startswith("p") else "../validation")
        data = load(base / key / "candidates.json")
        extra = load(AUDIT / f"{key}-peaks.json")
        if extra["different"] or extra["video_sha256"] != data["video_sha256"]:
            raise ValueError("Wrong weak heatmaps")
        data["weak"] = extra["weak"]
        return data
    return load(Path("../contacts" if key == "train3" else "../weak") / f"{key}.json")


def raw_path(row, d):
    if d["video_sha256"] != row["video_sha256"] or len(d["blobs"]) != len(row["frame_times_s"]):
        raise ValueError("Wrong candidate cache")
    selected = {int(i): p for i, p in d["selected"].items()}
    return associate(row["frame_times_s"], d["blobs"], selected, row["camera"]["image_size_px"])


def assemble(folder, stereo_only=False):
    proxies = {arm: Counter() for arm in ("pinned", "tuned")}
    tracks = []
    paired = {}
    for key in CHECK if stereo_only else CHECK + REVIEW:
        errors = {}
        _, row = video_row(key)
        lens = camera(key, row)
        pair = load(folder / f"{key}.json")
        for name, cache in pair.items():
            raw = raw_path(row, cache)
            path = lens.path(raw) if lens and lens.d.size else raw
            updated = replace(row, path)
            if key in CHECK:
                proxy = {
                    int(i): p for i, p in load(AUDIT / "full" / f"{key}-proxy.json")[0].items()
                }
                err = distances(updated, cache, proxy)
                errors[name] = err
                counters = proxies[name]
                counters.update(
                    {
                        "supported": len(err),
                        "observed": len(path),
                        "frames": len(cache["blobs"]),
                        "nonempty": sum(bool(b) for b in cache["blobs"]),
                    }
                )
                for radius in (8, 12, 20):
                    counters[f"available_{radius}"] += int(sum(err[:, 0] <= radius))
                    counters[f"selected_{radius}"] += int(sum(err[:, 2] <= radius))
            else:
                tracks.append(dict(updated, id=key + "-" + name))
            print(key, name, len(raw), flush=True)
        if key in CHECK:
            paired[key] = {}
            for metric, column in (("available", 0), ("selected", 2)):
                before, after = (errors[arm][:, column] <= 12 for arm in ("pinned", "tuned"))
                paired[key][metric] = {
                    "supported": len(before),
                    "matched_both": int((before & after).sum()),
                    "gain": int((after & ~before).sum()),
                    "loss": int((before & ~after).sum()),
                }
            paired[key]["new_candidates_selected"] = int(
                (
                    (errors["pinned"][:, 0] > 12)
                    & (errors["tuned"][:, 0] <= 12)
                    & (errors["tuned"][:, 2] <= 12)
                ).sum()
            )
    proxies["paired_12"] = paired
    if not stereo_only:
        write(folder / "tracks.jsonl", tracks)
    (folder / "stereo.json").write_text(json.dumps(proxies, indent=2))
    print(proxies)


def pose_calls(frame, times, threshold=0.55):
    # The no-pose branch is identical to the original. The optional branch
    # only adds moderate local peaks near rapid wrist or torso motion.
    return [
        t
        for t, p in peaks(frame, 0, 0.40)
        if p >= threshold or any(abs(t - u) <= 0.15 for u in times)
    ]


def detections(scores, ref):
    calls = {}
    for arm, signal in scores.items():
        calls[arm] = [t for t, _ in peaks(signal, 0, 0.55) if valid(t, ref)]
    return calls


def found(truth, calls):
    return {i for i, _ in match_pairs(truth, calls, 0.1)}


def original_misses(truth, signals, combined, ref):
    # Reproduce precisely the interventions included in the prior miss inventory.
    candidates = [combined]
    for variant in signals.values():
        candidates.append([t for t, _ in peaks(variant, 0, 0.55) if valid(t, ref)])
    candidates.append([t for t, _ in peaks(signals["original"], 0, 0.35) if valid(t, ref)])
    covered = set().union(*(found(truth, c) for c in candidates))
    return sorted(set(range(len(truth))) - covered)


def groups():
    for suite, base, labels, guard, keys in suites(Path("..")):
        folder = AUDIT / ("weak" if guard else "history")
        original = index(read_rows(folder / "pred/frames.jsonl"))
        model_dir = base / "combined" if guard else Path("../feedback")
        v3 = index(read_rows(model_dir / "ball/B/events.jsonl"))
        combo = index(read_rows(base / "combined/detected/events.jsonl"))
        link = base.parent / (("link" if suite == "tripod" else "1-link") if guard else "linked")
        linked = index(read_rows(link / "combined/v5b-real/B/frames.jsonl"))
        motion = (
            index(
                read_rows(Path("motion-tripod.jsonl" if suite == "tripod" else "motion-val.jsonl"))
            )
            if guard
            else {}
        )
        for key in keys:
            ref = labels[key]
            if key in motion and ref["video_sha256"] != motion[key]["video_sha256"]:
                raise ValueError("Wrong pose report")
            signals = {
                k.split("-", 1)[1]: v for k, v in original.items() if k.startswith(key + "-")
            }
            signals["linked"] = linked[key]
            truth = [t for t in ref["hits_s"] if valid(t, ref)]
            combined = [e["time_s"] for e in combo[key]["hits"] if valid(e["time_s"], ref)]
            old = [e["time_s"] for e in v3[key]["hits"]]
            yield (
                suite,
                key,
                ref,
                truth,
                signals,
                combined,
                motion.get(key, {}).get("motion_s", []),
                old,
            )


def inventory():
    result = []
    for suite, key, ref, truth, signals, combo, pose, _ in groups():
        remaining = original_misses(truth, signals, combo, ref)
        for i in remaining:
            t = truth[i]
            nearby = [(u, p) for u, p in peaks(signals["original"], 0, 0.01) if abs(t - u) <= 0.1]
            result.append(
                {
                    "id": key,
                    "video_sha256": ref["video_sha256"],
                    "suite": suite,
                    "time_s": t,
                    "peak": max((p for u, p in nearby), default=0.0),
                    "motion": any(abs(t - u) <= 0.15 for u in pose) if pose else None,
                }
            )
    counts = Counter(x["suite"] for x in result)
    if counts != {"tripod": 5, "validation": 53, "historical": 14}:
        raise ValueError(f"Unexpected unresolved inventory {counts}")
    with (OUT / "misses.json").open("x") as f:
        json.dump(result, f)
    for group in sorted(counts):
        subset = [v for v in result if v["suite"] == group]
        print(
            group,
            len(subset),
            sum(v["peak"] >= 0.1 for v in subset),
            sum(v["motion"] is True for v in subset),
        )


def assess(folder):
    new = index(read_rows(folder / "pred/frames.jsonl"))
    misses = load(OUT / "misses.json")
    report = {}
    for suite, key, ref, truth, signals, combo, pose, old in groups():
        group = report.setdefault(
            suite,
            {"truth": {}, "arms": {}, "rescued": Counter(), "bounces": {}, "bounce_truth": {}},
        )
        group["truth"][key] = truth
        subset = {
            i
            for i, t in enumerate(truth)
            if any(v["id"] == key and v["time_s"] == t for v in misses)
        }
        subset_signals = {a: signals[a] for a in ("original", "bridge", "extend")}
        for arm in ("pinned", "tuned"):
            s = new[key + "-" + arm]
            if s["frame_times_s"] != signals["original"]["frame_times_s"]:
                raise ValueError("Mismatched replay")
            subset_signals[arm] = s
        for source in ("bridge", "extend"):
            track = subset_signals[source]
            if track["frame_times_s"] != subset_signals["tuned"]["frame_times_s"]:
                raise ValueError("Fusion clock mismatch")
            avg = (np.array(track["probabilities"]) + subset_signals["tuned"]["probabilities"]) / 2
            subset_signals[source + "_avg"] = dict(track, probabilities=avg.tolist())
        arms = detections(subset_signals, ref)
        for arm, signal in subset_signals.items():
            accepted, _ = select(key, old, signal)
            arms["fusion_" + arm] = [e["time_s"] for e in accepted if valid(e["time_s"], ref)]
        if arms["fusion_original"] != combo:
            raise ValueError("Combined replay mismatch")
        before, after = (found(truth, arms[k]) for k in ("pinned", "tuned"))
        group.setdefault("paired", {})[key] = {
            "truth": len(truth),
            "pinned_calls": len(arms["pinned"]),
            "tuned_calls": len(arms["tuned"]),
            "matched_both": len(before & after),
            "gain": len(after - before),
            "loss": len(before - after),
            "rescued": len(after & subset),
        }
        if suite != "historical":
            events = [e for e in ref["events"] if e["kind"] == "bounce"]
            mask = dict(ref, approx_s=[e["time_s"] for e in events if e.get("uncertain")])
            group["bounce_truth"][key] = [e["time_s"] for e in events if valid(e["time_s"], mask)]
            for arm, s in subset_signals.items():
                group["bounces"].setdefault(arm, {})[key] = [
                    t for t, _ in peaks(s, 1, 0.55) if valid(t, mask)
                ]
            for arm in ("original", "tuned"):
                s = subset_signals[arm]
                for tag, c in [
                    ("pose", pose_calls(s, pose)),
                    ("lower", [t for t, _ in peaks(s, 0, 0.40)]),
                ]:
                    arms[arm + "_" + tag] = [t for t in c if valid(t, ref)]
        for arm, c in arms.items():
            group["arms"].setdefault(arm, {})[key] = c
            group["rescued"][arm] += len(subset & found(truth, c))
        print(
            key,
            len(truth),
            [
                (arm, len(found(truth, arms[arm])), len(arms[arm]))
                for arm in ("original", "pinned", "tuned")
            ],
        )
    for suite, d in report.items():
        d["hits"] = summarize(d.pop("truth"), d.pop("arms"))
        bt = d.pop("bounce_truth")
        if bt:
            d["bounces"] = summarize(bt, d["bounces"])
        print(suite, d["rescued"])
        for arm, scores in d["hits"].items():
            print(arm, *scores.values())
    (folder / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("inventory", "assemble", "stereo", "assess"))
    p.add_argument("--steps", type=int, default=240)
    a = p.parse_args()
    if a.action == "inventory":
        inventory()
    else:
        folder = OUT / f"replay-{a.steps}"
        if a.action == "assess":
            assess(folder)
        else:
            assemble(folder, stereo_only=a.action == "stereo")
