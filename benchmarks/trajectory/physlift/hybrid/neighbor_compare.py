"""Matched decoy/weight experiment and same-threshold timing comparisons."""

import csv
from pathlib import Path

import numpy as np
import torch

from compete import contact_offset, predict, refine_hits
from features import CONTACT_RADIUS, RATE
from holdout_score import (
    GROUPS,
    LIVE,
    SEEDS,
    archive,
    calibration_groups,
    candidates,
    matched,
    model_pair,
    read as read_json,
    tune,
)


def read(root, name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


def verify_inputs(root):
    for row in read(root, "neighbor_exposure.csv"):
        name = f"hy-{row['index']}.npz"
        with np.load(root / name) as augmented, np.load(root / "plain" / name) as clean:
            for field in ("y", "known"):
                np.testing.assert_array_equal(augmented[field], clean[field])
            changed = np.any(augmented["anchor"] != clean["anchor"])
            assert changed == (row["latched"] == "True"), name


def d4_curve(folder, arm, operating_threshold):
    scorer = archive()
    ref = read_json(LIVE / "meta.json")["refs"]["d4"]
    frame = torch.load(folder / "ud/anchored-frames.pt", weights_only=True)["d4"]
    points = candidates(scorer, {"d4": dict(ref, hits_s=ref["truth"])}, {"d4": frame})
    for cut in sorted({0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, operating_threshold}):
        found, calls = matched(scorer, points, cut)
        yield dict(
            arm=arm,
            threshold=cut,
            operating=cut == operating_threshold,
            matches=len(found),
            extra=calls - len(found),
        )


def full_offset_calibration(folder, arm, adjacent):
    """Calibrate the full-offset comparator on the same two development groups."""
    scorer = archive()
    labels = {
        k: dict(r, hits_s=r["truth"]) for k, r in read_json(LIVE / "meta.json")["refs"].items()
    }

    def points(group, split):
        frames = torch.load(folder / group / f"anchored-{split}.pt", weights_only=True)
        for f in frames.values():
            probs = np.array(f["probabilities"])
            probs[:, 0] = refine_hits(
                np.array(f["raw_hit"]), np.array(f["predicted_offset_s"]) / CONTACT_RADIUS
            )
            f["probabilities"] = probs.tolist()
        return candidates(scorer, labels, frames)

    tests = {g: points(g, "frames") for g in GROUPS}
    for g in GROUPS:
        previous, dev, other = calibration_groups(g, labels)
        calibration = points(g, "dev")
        assert sorted(calibration) == dev and sorted(tests[previous]) == other
        cut, _ = tune(scorer, calibration | tests[previous])
        for k, (truth, peaks) in tests[g].items():
            times = [t for t, p in peaks if p >= cut]
            pairs = scorer.match_pairs(truth, times, 0.1)
            used = {j for _, j in pairs}
            extra = [t for j, t in enumerate(times) if j not in used]
            old = [float(r["time_s"]) for r in adjacent if r["key"] == k]
            yield dict(
                arm=arm,
                group=g,
                key=k,
                cut=cut,
                hits=len(truth),
                matches=len(pairs),
                extra=len(extra),
                adjacent_recurring=len(scorer.match_pairs(old, extra, 0.18)),
            )


def ownership_check(folder, arm, adjacent):
    """Compare branch evidence at identical reviewed timestamps across training arms."""
    for group in ("bc", "ud"):
        models = [model_pair(folder / group, seed)[1] for seed in SEEDS]
        rows = [r for r in adjacent if r["group"] == group]
        for key in sorted({r["key"] for r in rows}):
            trace = {}
            predict(models, key, trace)
            for r in rows:
                if r["key"] != key:
                    continue
                tick = round(float(r["time_s"]) * RATE)
                yield dict(
                    arm=arm,
                    key=key,
                    reviewed_s=r["time_s"],
                    extra_nearby_s=r["extra_nearby_s"],
                    anchor=trace["anchor"][tick, 0],
                    fragment=trace["fragments"][tick, 0],
                    fragment_weight=trace["weight"][tick, 0],
                    live=trace["live"][tick],
                    fused=trace["unrefined"][tick, 0],
                )


def timing_check(folder, arm, cuts):
    """Change only inference-time displacement; keep every clip's operating threshold fixed."""
    scorer = archive()
    labels = {
        k: dict(r, hits_s=r["truth"]) for k, r in read_json(LIVE / "meta.json")["refs"].items()
    }
    found = {}
    calls = {}
    for group, cut in cuts.items():
        frames = torch.load(folder / group / "anchored-frames.pt", weights_only=True)
        for key, frame in frames.items():
            raw = np.array(frame["raw_hit"])
            delta = np.array(frame["predicted_offset_s"])
            for mode in ("raw", "full", "soft35to70", "hard35", "soft0to35"):
                shift = None if mode == "raw" else contact_offset(delta, mode)
                probs = np.array(frame["probabilities"])
                probs[:, 0] = raw if shift is None else refine_hits(raw, shift / CONTACT_RADIUS)
                truth, peaks = candidates(
                    scorer, labels, {key: dict(frame, probabilities=probs.tolist())}
                )[key]
                times = [t for t, p in peaks if p >= cut]
                calls[mode] = calls.get(mode, 0) + len(times)
                errors = found.setdefault(mode, {})
                for i, j in scorer.match_pairs(truth, times, 0.1):
                    errors[key, i] = abs(times[j] - truth[i]) * 1000
    common = sorted(set.intersection(*(set(d) for d in found.values())))
    for mode, errors in found.items():
        paired = [errors[k] for k in common]
        yield dict(
            arm=arm,
            timing=mode,
            matches=len(errors),
            extra=calls[mode] - len(errors),
            gained_vs_raw=len(errors.keys() - found["raw"].keys()),
            lost_vs_raw=len(found["raw"].keys() - errors.keys()),
            common=len(common),
            median_ms=np.median(paired),
            mean_ms=np.mean(paired),
            p90_ms=np.percentile(paired, 90),
        )


def compare():
    root = Path(".")
    verify_inputs(root)
    results = []
    curves = []
    timing = []
    ownership = []
    full_scores = []
    for arm in ("plain-12", "plain-4", "neighbor-12", "neighbor-4"):
        folder = root if arm == "neighbor-4" else root / arm
        metrics = {
            r["group"]: r
            for r in read(folder, "neighbor.csv")
            if r["mode"] == "pooled" and r["model"] == "anchored"
        }
        contacts = read(folder, "neighbor_contacts.csv")
        counts = read(folder, "neighbor_offsets.csv")
        review = read(folder, "neighbor_review.csv")
        adjacent = [r for r in review if r["bucket"] == "2"]
        peak = metrics["all"]
        full_scores.extend(full_offset_calibration(folder, arm, adjacent))
        ownership.extend(ownership_check(folder, arm, adjacent))
        curves.extend(d4_curve(folder, arm, float(metrics["ud"]["threshold"])))
        if arm in ("neighbor-4", "plain-12"):
            # Reproduce the previous model at its published full-offset operating points.
            cuts = read(root, "activity.csv") if arm == "plain-12" else metrics.values()
            timing.extend(
                timing_check(
                    folder,
                    arm,
                    {
                        r["group"]: float(r["threshold"])
                        for r in cuts
                        if r["mode"] == "pooled"
                        and r["model"] == "anchored"
                        and r["group"] != "all"
                    },
                )
            )
        common = [c for c in contacts if all(c[n + "_s"] for n in ("raw", "full", "refined"))]
        for name in ("raw", "full", "refined"):
            matches = sum(int(r[name + "_matches"]) for r in counts)
            extra = sum(int(r[name + "_extra"]) for r in counts)
            row = dict(
                arm=arm,
                timing=name,
                matches=matches,
                extra=extra,
                f1=2 * matches / (690 + matches + extra),
                shared_hits=len(common),
                median_error_ms=np.median(
                    [1000 * abs(float(c[name + "_s"]) - float(c["ref_s"])) for c in common]
                ),
                d4_matches=sum(bool(c[name + "_s"]) for c in contacts if c["key"] == "d4"),
                ud_threshold=metrics["ud"]["threshold"],
                adjacent_recurring="",
                downtime_recurring="",
                ap="",
            )
            if name == "refined":
                assert (matches, extra) == (int(peak["matches"]), int(peak["extra"]))
                row.update(
                    adjacent_recurring=sum(bool(r["extra_nearby_s"]) for r in adjacent),
                    downtime_recurring=sum(
                        bool(r["extra_nearby_s"]) for r in review if r["bucket"] == "1"
                    ),
                    ap=peak["ap"],
                )
            results.append(row)
    for file, rows in [
        ("neighbor_comparison.csv", results),
        ("neighbor_d4.csv", curves),
        ("neighbor_timing.csv", timing),
        ("neighbor_ownership.csv", ownership),
        ("neighbor_full.csv", full_scores),
    ]:
        with open(file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    compare()
