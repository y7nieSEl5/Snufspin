"""Fit temporal classifiers from provisional, visually read stroke labels. Hold dates out."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from contact_sequence import fit
from score import index, read_rows
from stroke_motion import evidence, profiles, stroke
from stroke_net import WIDTH, SwingNet, arm_inputs, infer, save, sequences
from swing_path import path, revise

PAD = 2


def data(root, labels):
    dense = index(
        r for p in sorted((root / "attributes/dense").glob("*.jsonl")) for r in read_rows(p)
    )
    with gzip.open(root / "dev-rev50-176.json.gz") as f:
        refs = {r["key"]: r for r in json.load(f)}
        old = {key: dict(r["track"], id=key) for key, r in refs.items()}
    refs.update(
        {r["id"]: dict(r, truth=r["hits_s"]) for r in read_rows(root / "assisted/marks.jsonl")}
    )
    clips = {}
    if set(labels) != {"p2", "p3", "t1", "t2", "t3", "v4", "v5"}:
        raise ValueError("Expected all seven labeled clips")
    for k, meta in labels.items():
        if meta["group"] != {"p": "tripod", "v": "validation", "t": "september"}[k[0]]:
            raise ValueError("Incorrect date split")
        if any(
            label not in ("f", "b") or meta["hands"][p] not in ("right", "left")
            for _, p, label in meta["swings"]
        ):
            raise ValueError("Invalid stroke labels")
        track = (
            old[k] if k in old else json.loads((root / "tracks" / k / "gap-only.jsonl").read_text())
        )
        if meta["video_sha256"] != track["video_sha256"]:
            raise ValueError("Wrong label source")
        pose = dense[k]
        times = [s[0] for s in meta["swings"]]
        rows = sequences(track, pose, times, PAD)
        records = evidence(track, pose, times)
        hands, _ = profiles(records)
        baseline = []
        for t, item in zip(times, records, strict=True):
            hand = hands.get(item["track_id"]) if item else None
            pred = revise(stroke(item, hand), path(pose, t, item, hand))
            baseline.append((item["track_id"], pred[0]) if pred else None)
        ref = refs[k]
        neg = [
            t + dt
            for t in times
            for dt in (-0.45, 0.45)
            if 0.4 < t + dt < track["frame_times_s"][-1] - 0.4
            and all(abs(u - t - dt) > 0.36 for u in ref["truth"] + ref["approx_s"] + times)
            and not any(a <= t + dt <= b for a, b in ref["unknown_s"])
        ]
        negatives = sequences(track, pose, neg[::2], PAD)
        clips[k] = dict(meta, rows=rows, baseline=baseline, negatives=negatives)
    return clips


def train_arm(clips):
    rows = [
        (arm_inputs(x[PAD:-PAD]), c["hands"][p] == "right")
        for c in clips
        for i, p, _, x in c["rows"]
        if c["swings"][i][1] == p
    ]
    x, y = map(np.array, zip(*rows))
    return np.array(fit(np.vstack([x, -x]), np.r_[y, ~y], penalty=100)["weights"])


def train(clips, seed=731, epochs=32):
    torch.manual_seed(seed)
    model = SwingNet()
    xs = []
    ys = []
    for clip in clips:
        for i, p, side, x in clip["rows"]:
            _, target, label = clip["swings"][i]
            pos = p == target
            xs.append(x)
            ys.append([pos, clip["hands"][target] == "right", label == "f"])
        for _, _, _, x in clip["negatives"]:
            xs.append(x)
            ys.append([False, False, False])
    x = torch.tensor(np.stack(xs))
    y = torch.tensor(ys, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.025)
    for epoch in range(epochs):
        for chunk in torch.randperm(len(x)).split(64):
            a, b, c = y[chunk].T
            idx = torch.randint(2 * PAD + 1, (len(chunk), 1)) + torch.arange(WIDTH)
            u = x[chunk[:, None], idx].reshape(len(chunk), WIDTH, 9, 3)
            u[:, :, :, :2] += torch.randn_like(u[:, :, :, :2]) * 0.035 * u[:, :, :, 2:]
            u *= torch.rand(len(chunk), WIDTH, 9, 1) > 0.075
            u[:, :, 8] *= torch.rand(len(chunk), 1, 1) > 0.3
            z = model(u.flatten(2))
            pred = torch.where(b.bool(), z[:, 2], z[:, 3])
            loss = F.binary_cross_entropy_with_logits(z[:, 0], a, pos_weight=torch.tensor(2.0))
            for value, target in [(z[:, 1], b), (pred, c)]:
                error = F.binary_cross_entropy_with_logits(value, target, reduction="none")
                loss += (error * a).sum() / a.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.arm_weights.copy_(torch.from_numpy(train_arm(clips)))
    return model.eval()


def metrics(clip, predicted):
    counts = Counter()
    for (_, pid, label), guess in zip(clip["swings"], predicted, strict=True):
        counts["total"] += 1
        counts[label + "_total"] += 1
        if guess:
            counts["classified"] += 1
            if guess == (pid, label):
                counts["correct"] += 1
                counts[label + "_correct"] += 1
            else:
                counts["wrong"] += 1
    return dict(counts)


def evaluate(model, clip):
    rows = [(i, p, side, x[PAD:-PAD]) for i, p, side, x in clip["rows"]]
    results, players = infer(model, rows, len(clip["swings"]))
    pred = [(v["track_id"], v["stroke"][0]) if v and v["stroke"] else None for v in results]
    return {
        "model": metrics(clip, pred),
        "rules": metrics(clip, clip["baseline"]),
        "players": players,
    }


def run(root, labels, dest):
    torch.set_num_threads(2)
    clips = data(root, json.loads(labels.read_text()))
    dest.mkdir()
    report = {}
    for group in sorted({c["group"] for c in clips.values()}):
        model = train([c for c in clips.values() if c["group"] != group])
        save(model, dest / (group + ".npz"))
        for k, c in clips.items():
            if c["group"] == group:
                report[k] = evaluate(model, c)
                print(k, report[k], flush=True)
    save(train(list(clips.values())), dest / "all-dates.npz")
    (dest / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["review", "labels", "output"]:
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    run(a.review, a.labels, a.output)
