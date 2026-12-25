"""Replay frozen out-of-fold candidates. No detector training or threshold retuning."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from contact_chain import edges, predict_chain, train_chain
from contact_flight import rally_features
from contact_geometry import refine_peaks
from contact_rgb import locate, read, sources
from contact_verifier import predict, train, visual_features


def match(truth, calls, tol=0.1):
    # Sorted interval matching maximizes cardinality for a fixed tolerance.
    tol += 1e-9  # Include exact boundary cases despite binary rounding.
    refs = iter(sorted(truth))
    r = next(refs, None)
    pairs = {}
    for t in sorted(calls):
        while r is not None and t > r + tol:
            r = next(refs, None)
        if r is not None and t >= r - tol:
            pairs[r] = abs(t - r) * 1000
            r = next(refs, None)
    return pairs


def evaluate(records, scores, refine=None, cutoff=0.86):
    matches = [0] * 4
    nref, ncalls, moved = 0, 0, 0
    errors = {}
    for k, d in records.items():
        nref += len(d["truth"])
        use = scores[k] >= cutoff
        calls = d[refine or "times"][use]
        ncalls += len(calls)
        moved += int((use & (d["times"] != d[refine or "times"])).sum())
        for i, tol in enumerate([0.02, 0.035, 0.05, 0.1]):
            pairs = match(d["truth"], calls, tol)
            matches[i] += len(pairs)
        errors.update({(k, r): v for r, v in pairs.items()})
    tp = matches[-1]
    return {
        "matches": matches,
        "extra": ncalls - tp,
        "miss": nref - tp,
        "f1": 2 * tp / (nref + ncalls),
        "moved": moved,
    }, errors


def prepare(root, dest):
    records = {}
    for k, (truth, peaks) in read(
        root / "hand-toss-net-01/frozen-model/oof-peaks.json"
    ).items():
        row, pose, _, info = sources(root, k)
        peaks = [(t, p) for t, p in peaks if p >= 0.4]
        times, score = np.array(peaks).T
        fits = refine_peaks(row, peaks)
        stable = refine_peaks(row, peaks, consensus=True)
        adjusted = np.array([f[0] for f in fits])
        players = list(locate(row, pose, times))
        flight, sequence = rally_features(row, times, score, players)
        with np.load(dest / "rgb" / f"{k}.npz") as cache:
            assert str(cache["sha"]) in (info["video_sha256"], info["proxy_sha256"])
            np.testing.assert_array_equal(times, cache["times"])
            rgb = visual_features(cache["features"], cache["valid"])
        records[k] = {
            "truth": truth,
            "times": times,
            "score": score,
            "adjusted": adjusted,
            "stable": np.array([f[0] for f in stable]),
            "edges": edges(times, players),
            "rgb": rgb,
            "flight": flight,
            "sequence": sequence,
        }
    return records


def report(records, scores, refine=None, cutoff=0.86):
    stats, err = evaluate(records, scores, refine, cutoff)
    _, baseline = evaluate(records, {k: d["score"] for k, d in records.items()})
    common = err.keys() & baseline.keys()
    stats["common"] = len(common)
    for name, values in [("baseline_ms", baseline), ("candidate_ms", err)]:
        stats[name] = (
            np.percentile([values[key] for key in common], [50, 90]).round(3).tolist()
        )
    return stats


def diagnostic(root, dest):
    """G1/G2 have complete peaks but no archived full pose stream."""
    review = root / "blind-head-to-head-01"
    refs = read(review / "annotations/reviewed.json")
    clips = {}
    outputs = {}
    with np.load(dest / "intervals.npz") as model:
        for key in ("g1", "g2"):
            peaks = read(root / f"trim-v1-review/data/{key}-peaks.json")
            info = read(review / f"review/{key}.json")
            assert (
                peaks["video_sha256"]
                == info["video_sha256"]
                == refs[key]["video_sha256"]
            )
            times, score = np.array(
                [(t, p) for t, p in peaks["hit_peaks"] if p >= 0.4]
            ).T
            truth = np.array(info["times"])[refs[key]["hit_frames"]]
            clips[key] = {
                "times": times,
                "score": score,
                "truth": truth,
                "edges": edges(times, [None] * len(times)),
            }
            outputs[key] = predict_chain(model, clips[key])
    return {
        "baseline": evaluate(clips, {k: d["score"] for k, d in clips.items()})[0],
        "intervals": evaluate(clips, outputs, cutoff=0.43)[0],
        "g1": [
            [float(t), float(p), float(z)]
            for t, p, z in zip(
                clips["g1"]["times"], clips["g1"]["score"], outputs["g1"]
            )
            if min(abs(t - 22.27), abs(t - 46.3)) < 0.1
        ],
    }


def predictions_to_arrays(scores):
    return {k: np.asarray(v) for k, v in scores.items()}


def replay(root, dest):
    records = prepare(root, dest)
    folds = read(root / "hand-toss-net-01/frozen-model/policy.json")["folds"]
    scores = {k: d["score"] for k, d in records.items()}
    results = {
        "baseline": report(records, scores),
        "geometry": report(records, scores, "adjusted"),
        "consensus": report(records, scores, "stable"),
    }
    # Fixed posterior threshold for every arm, approximately half baseline F1.
    cutoff = 0.43
    predictions = {}
    for g, f in folds.items():
        subset = {k: records[k] for k in f["test"]}
        for name, mode in [
            ("baseline", None),
            ("geometry", "adjusted"),
            ("consensus", "stable"),
        ]:
            results[name].setdefault("folds", {})[g] = evaluate(subset, scores, mode)[0]
    results["coverage"] = {
        "candidates": sum(len(d["score"]) for d in records.values()),
        "crops": sum(int(np.any(d["rgb"], axis=1).sum()) for d in records.values()),
        "incoming": sum(int(d["flight"][:, 0].sum()) for d in records.values()),
        "outgoing": sum(int(d["flight"][:, 5].sum()) for d in records.values()),
        "net": sum(int((d["flight"][:, 9] != 0).sum()) for d in records.values()),
    }

    for blocks in [
        ("intervals",),
        ("chain",),
        (),
        ("rgb",),
        ("flight",),
        ("sequence",),
        ("flight", "sequence"),
        ("flight", "sequence", "rgb"),
    ]:
        name = "+".join(blocks) or "score"
        oof = {}

        def fit(data, name=name, blocks=blocks):
            if name == "intervals":
                return train_chain([dict(d, edges=d["edges"][:, :2]) for d in data])
            return train_chain(data) if name == "chain" else train(data, blocks)

        infer = predict_chain if name in ("chain", "intervals") else predict
        for fold in folds.values():
            assert set(fold["train"]).isdisjoint(fold["test"])
            model = fit([records[k] for k in fold["train"]])
            for k in fold["test"]:
                assert k not in oof
                oof[k] = infer(model, records[k])
        assert oof.keys() == records.keys()
        results[name] = report(records, oof, cutoff=cutoff)
        results[name]["folds"] = {
            g: evaluate({k: records[k] for k in f["test"]}, oof, cutoff=cutoff)[0]
            for g, f in folds.items()
        }
        predictions[name] = {k: v.tolist() for k, v in oof.items()}
        np.savez(dest / f"{name}.npz", cutoff=cutoff, **fit(list(records.values())))
    results["combined_with_geometry"] = report(
        records,
        predictions_to_arrays(predictions["flight+sequence+rgb"]),
        "stable",
        cutoff,
    )
    results["intervals_with_geometry"] = report(
        records, predictions_to_arrays(predictions["intervals"]), "stable", cutoff
    )
    predictions["candidates"] = {
        k: {
            field: d[field].tolist()
            for field in ("times", "score", "adjusted", "stable")
        }
        for k, d in records.items()
    }
    with (dest / "contact_results.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "arm",
                "group",
                "within20",
                "within35",
                "within50",
                "within100",
                "extra",
                "missed",
                "f1",
                "moved",
            ]
        )
        for name, stats in results.items():
            if "matches" not in stats:
                continue
            for key, values in [("all", stats), *stats.get("folds", {}).items()]:
                writer.writerow(
                    [
                        name,
                        key,
                        *values["matches"],
                        values["extra"],
                        values["miss"],
                        round(values["f1"], 6),
                        values["moved"],
                    ]
                )
    results["g_replay"] = diagnostic(root, dest)
    (dest / "metrics.json").write_text(json.dumps(results, indent=2))
    (dest / "predictions.json").write_text(json.dumps(predictions))
    for name, stats in results.items():
        print(name, {k: v for k, v in stats.items() if k != "folds"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    replay(args.root, args.dest)
