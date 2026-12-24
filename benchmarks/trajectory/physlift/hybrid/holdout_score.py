"""Match on source clocks using the archived parity scorer. Never tune on test peaks."""

import csv
import json
import os
import sys
from pathlib import Path

import torch

import compete
import gate
from data import LIVE, TAG, read
from holdouts import GROUPS, SEEDS, split
from path_net import AnchoredPathNet, PathNet


def archive():
    sys.path[:0] = [
        os.environ.get("RALLY_HELPERS", str(TAG / "activity-v6/benchmarks/trajectory/rally-tagger")),
        str(TAG / "activity-v6"),
    ]
    import joint_eval

    return joint_eval


def model_pair(group, seed):
    root = Path(group)
    models = []
    for kind, cls in (("gate", PathNet), ("multi", AnchoredPathNet)):
        weights = torch.load(root / f"{kind}-{seed}.pt", weights_only=True)
        if cls is AnchoredPathNet:
            net = cls.from_checkpoint(weights)
        else:
            net = cls()
            net.load_state_dict(weights)
        net = net.cuda().eval()
        models.append(net)
    selected, anchored = models
    for k, v in selected.state_dict().items():
        assert torch.equal(v, anchored.anchor.state_dict()[k]), (group, seed, k)
    return models


def valid(row, u):
    return not any(a <= u < b for a, b in row["unknown_s"]) and all(
        abs(t - u) > 0.1 for t in row["approx_s"]
    )


def candidates(scorer, labels, frames):
    return {
        k: (
            [u for u in labels[k]["hits_s"] if valid(labels[k], u)],
            [(u, p) for u, p in scorer.peaks(f, 0, 0.0) if valid(labels[k], u)],
        )
        for k, f in frames.items()
    }


def matched(scorer, points, threshold):
    ids = set()
    calls = 0
    for k, (truth, peaks) in points.items():
        predicted = [u for u, p in peaks if p >= threshold]
        calls += len(predicted)
        ids.update((k, i) for i, _ in scorer.match_pairs(truth, predicted, 0.1))
    return ids, calls


def metrics(tp, n, total):
    return dict(
        hits=total,
        calls=n,
        matches=tp,
        extra=n - tp,
        missed=total - tp,
        precision=tp / max(n, 1),
        recall=tp / total,
        f1=2 * tp / (total + n),
    )


def tune(scorer, points):
    total = sum(len(t) for t, _ in points.values())

    def f1(th):
        ids, n = matched(scorer, points, th)
        return 2 * len(ids) / (total + n)

    threshold = max([i / 100 for i in range(5, 100)], key=f1)
    return threshold, f1(threshold)


def fold(group):
    scorer = archive()
    refs = read(LIVE / "meta.json")["refs"]
    labels = {k: dict(v, hits_s=v["truth"]) for k, v in refs.items()}
    empty = {k: dict(samples=[]) for k in labels}
    train, dev, test = split(group, refs)
    pairs = [model_pair(group, s) for s in SEEDS]
    result = []
    for name, predict, models in zip(
        ("selected", "anchored"), (gate.predict, compete.predict), zip(*pairs)
    ):
        calibration = {k: predict(models, k) for k in dev}
        threshold, f1 = tune(scorer, candidates(scorer, labels, calibration))
        assert scorer.evaluate(calibration, labels, empty, threshold)["f1"] == f1
        frames = {k: predict(models, k) for k in test}
        points = candidates(scorer, labels, frames)
        for mode, th in (("calibrated", threshold), ("fixed", 0.55)):
            ids, n = matched(scorer, points, th)
            official = scorer.evaluate(frames, labels, empty, th)
            assert (len(ids), n) == (official["matched"], official["calls"])
            for k, (truth, peaks) in points.items():
                found = [i for clip, i in ids if clip == k]
                result.append(
                    dict(
                        group=group,
                        dev=GROUPS[(GROUPS.index(group) + 1) % 6],
                        key=k,
                        model=name,
                        mode=mode,
                        threshold=th,
                        dev_f1=f1 if mode == "calibrated" else None,
                        group_ap=official["ap"],
                        hits=len(truth),
                        calls=sum(p >= th for _, p in peaks),
                        found=sorted(found),
                    )
                )
            print(group, name, th, official["matched"], n, official["total"], flush=True)
        torch.save(calibration, Path(group) / (name + "-dev.pt"))
        torch.save(frames, Path(group) / (name + "-frames.pt"))
    (Path(group) / "scores.json").write_text(json.dumps(result))


def calibration_groups(group, keys):
    """Both predictors must exclude the target session from fitting."""
    previous = GROUPS[GROUPS.index(group) - 1]
    train, dev, test = split(group, keys)
    other_train, other_dev, other_test = split(previous, keys)
    assert other_dev == test and set(other_test).isdisjoint(dev)
    assert set(test).isdisjoint(train + other_train + dev + other_test)
    return previous, dev, other_test


def pooled_calibration(scorer, labels, records):
    for group in GROUPS:
        previous, dev, other = calibration_groups(group, labels)
        for model in ("selected", "anchored"):

            def load(g, kind):
                return torch.load(Path(g) / f"{model}-{kind}.pt", weights_only=True)

            # Use raw scores only. The previous fold's tuned threshold depends
            # on this test session and must never be used here.
            first = load(group, "dev")
            second = load(previous, "frames")
            assert sorted(first) == dev and sorted(second) == other
            threshold, f1 = tune(scorer, candidates(scorer, labels, first | second))
            frames = load(group, "frames")
            points = candidates(scorer, labels, frames)
            ids, calls = matched(scorer, points, threshold)
            official = scorer.evaluate(
                frames, labels, {k: dict(samples=[]) for k in labels}, threshold
            )
            assert (len(ids), calls) == (official["matched"], official["calls"])
            for r in records:
                if (r["mode"], r["group"], r["model"]) == ("calibrated", group, model):
                    k = r["key"]
                    yield dict(
                        r,
                        mode="pooled",
                        dev=r["dev"] + "+" + previous,
                        threshold=threshold,
                        dev_f1=f1,
                        calls=sum(p >= threshold for _, p in points[k][1]),
                        found=sorted(i for clip, i in ids if clip == k),
                    )


def summarize():
    scorer = archive()
    labels = {k: dict(r, hits_s=r["truth"]) for k, r in read(LIVE / "meta.json")["refs"].items()}
    empty = {k: dict(samples=[]) for k in labels}
    records = [r for g in GROUPS for r in read(Path(g) / "scores.json")]
    assert len(records) == 29 * 4
    records += list(pooled_calibration(scorer, labels, records))
    assert len(records) == 29 * 6
    pool = {}
    for model in ("selected", "anchored"):
        frames = {}
        for g in GROUPS:
            part = torch.load(Path(g) / (model + "-frames.pt"), weights_only=True)
            assert frames.keys().isdisjoint(part)
            frames.update(part)
        assert frames.keys() == labels.keys()
        pool[model] = scorer.evaluate(frames, labels, empty, 0.55)
        assert pool[model]["total"] == 690
    table = []
    for mode in ("pooled", "calibrated", "fixed"):
        for group in (*GROUPS, "all"):
            for model in ("selected", "anchored"):
                rows = [
                    r
                    for r in records
                    if r["mode"] == mode and r["model"] == model and group in ("all", r["group"])
                ]
                assert len({r["key"] for r in rows}) == len(rows)
                score = metrics(
                    sum(len(r["found"]) for r in rows),
                    sum(r["calls"] for r in rows),
                    sum(r["hits"] for r in rows),
                )
                if group == "all" and mode == "fixed":
                    assert score["f1"] == pool[model]["f1"]
                table.append(
                    dict(
                        mode=mode,
                        group=group,
                        model=model,
                        dev=rows[0]["dev"] if group != "all" else "",
                        threshold=rows[0]["threshold"] if group != "all" or mode == "fixed" else "",
                        dev_f1=rows[0]["dev_f1"] if group != "all" else "",
                        **score,
                        ap=rows[0]["group_ap"] if group != "all" else pool[model]["ap"],
                    )
                )
    clips = []
    for mode in ("pooled", "calibrated", "fixed"):
        for key in sorted(labels):
            a, b = [r for r in records if r["mode"] == mode and r["key"] == key]
            assert a["model"] == "selected" and b["model"] == "anchored" and a["hits"] == b["hits"]
            x, y = set(a["found"]), set(b["found"])
            clips.append(
                dict(
                    mode=mode,
                    group=a["group"],
                    key=key,
                    hits=a["hits"],
                    selected_matches=len(x),
                    selected_extra=a["calls"] - len(x),
                    anchored_matches=len(y),
                    anchored_extra=b["calls"] - len(y),
                    recovered=len(y - x),
                    lost=len(x - y),
                )
            )
    for filename, rows in [("neighbor.csv", table), ("neighbor_clips.csv", clips)]:
        with open(filename, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summarize()
    else:
        fold(sys.argv[1])
