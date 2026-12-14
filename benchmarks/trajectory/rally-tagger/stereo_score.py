"""Score development interventions separately from the frame proxy audit."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from frame_score import peaks, reference, reviewed
from motion_support import recover
from score import index, match_pairs, read_rows
from stereo_audit import PAIRS, counts, distances, load, path_for, primary, replace


def matches(truth, calls):
    return {i for i, _ in match_pairs(truth, calls, 0.100)}


def summarize(labels, arms):
    out = {}
    base = None
    for arm, clips in arms.items():
        found = set()
        total = pred = 0
        for key, truth in labels.items():
            calls = clips[key]
            total += len(truth)
            pred += len(calls)
            found.update((key, i) for i in matches(truth, calls))
        if base is None:
            base = found
        out[arm] = {
            "matched": len(found),
            "calls": pred,
            "total": total,
            "gain": len(found - base),
            "loss": len(base - found),
            "f1": round(2 * len(found) / (pred + total), 4),
        }
    return out


def audit(dest):
    labels = index(read_rows(Path("../abcd/reviewed-final/train.jsonl")))
    frames = index(read_rows(dest / "pred/frames.jsonl"))
    report = {}
    sources = {k: primary(k) for k in PAIRS}
    # Reuse conditioned paths across thresholds.
    corrected = {}
    for key, (row, data) in sources.items():
        for extension in (False, True):
            updated = recover(row["frame_times_s"], path_for(row), data["weak"], extension)
            corrected[key, extension] = replace(row, updated)
    for radius in [8, 12, 20]:
        by_view = Counter()
        by_group = {
            n: Counter() for n in ("primary", "external", "bridge", "extend", "external_extend")
        }
        for key in PAIRS:
            row, data = sources[key]
            summary = load(dest / f"{key}.json")
            for counts_by_radius in summary["views"].values():
                by_view.update(counts_by_radius[str(radius)])
            proxy, exterior = load(dest / f"{key}-proxy.json")
            proxy = {int(i): p for i, p in proxy.items()}
            exterior = {int(i): p for i, p in exterior.items()}
            for name, pts in [
                ("primary", proxy),
                ("external", exterior),
                ("bridge", proxy),
                ("extend", proxy),
                ("external_extend", exterior),
            ]:
                changed = row
                if name in ("bridge", "extend", "external_extend"):
                    changed = corrected[key, name.endswith("extend")]
                err = distances(changed, data, pts)
                if name in ("bridge", "extend", "external_extend"):
                    by_group[name].update({"tracked": int(sum(err[:, 2] <= radius))})
                else:
                    by_group[name].update(counts(err, radius))
        by_view.pop("weak_only", None)
        report[str(radius)] = {"all": by_view, **by_group}
    for k, kind in enumerate(("hit", "bounce")):
        truth = {key: reference(r, kind) for key, r in labels.items()}
        results = {}
        for arm in ("original", "candidate", "projected", "external", "bridge", "extend"):
            results[arm] = {}
            for key, r in labels.items():
                signal = frames[f"{key}-{arm}"]
                if not np.allclose(
                    r["frame_times_s"],
                    signal["frame_times_s"][: len(r["frame_times_s"])],
                    atol=0.0001,
                    rtol=0,
                ):
                    raise ValueError("Review clock mismatch")
                results[arm][key] = [t for t, _ in peaks(signal, k, 0.55) if reviewed(r, kind, t)]
        report[kind] = summarize(truth, results)
        # Was a missed event actually surrounded by independently checked measurements?
        coverage = Counter()
        for key, events in truth.items():
            row, data = sources[key]
            times = np.array(row["frame_times_s"])
            proxy, _ = load(dest / f"{key}-proxy.json")
            proxy = {int(i): p for i, p in proxy.items()}
            err = distances(row, data, proxy)
            t = times[list(proxy)]
            found = matches(events, results["original"][key])
            for i, event in enumerate(events):
                before = (t >= event - 0.25) & (t < event)
                after = (t >= event) & (t < event + 0.25)
                good = err[:, 2] <= 12
                if min(sum(before), sum(after)) < 3:
                    group = "insufficient"
                elif min(sum(before & good), sum(after & good)) >= 3:
                    group = "tracked_both"
                else:
                    group = "sparse_track"
                coverage[group] += 1
                coverage[group + "_missed"] += int(i not in found)
        report[kind + "_support"] = coverage
    print(json.dumps(report, allow_nan=False))
    with (dest / "summary.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    audit(p.parse_args().dest)
