"""Offline inference on calibrated candidate streams and optional Stage 2 export."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import rows
from proposals import K, encode
from score import peaks
from train import Rally, predict_record


def decode(record, pred):
    t = record["t"]
    for j, kind in enumerate(("hit", "bounce")):
        p = pred["events"][:, j]
        for i in peaks(t, p):
            if p[i] >= 0.5:
                yield dict(kind=kind, time_s=float(t[i]), score=float(p[i]))


def shots(key, cam, record, pred, events):
    """Experimental Stage 2 bridge. Only export supported single-bounce intervals."""
    hits = sorted(e["time_s"] for e in events if e["kind"] == "hit")
    bounces = [e["time_s"] for e in events if e["kind"] == "bounce"]
    choice = pred["association"].argmax(1)
    t = record["t"]
    for j, (start, end) in enumerate(zip(hits, hits[1:])):
        impacts = [b for b in bounces if start < b < end]
        if len(impacts) != 1 or not 0.35 <= end - start <= 2.5:
            continue
        ix = np.flatnonzero((t > start) & (t < end) & (choice != K))
        if min(sum(t[ix] < impacts[0]), sum(t[ix] > impacts[0])) < 4:
            continue
        detections = [
            dict(time_s=t[i] - start, pixel=record["pixels"][i, choice[i]].tolist()) for i in ix
        ]
        score = [
            dict(frame=int(i), time_s=t[i] - start) for i in np.flatnonzero((t > start) & (t < end))
        ]
        yield dict(
            id=f"{key}-{j}",
            input=dict(
                camera=cam, detections=detections, duration_s=end - start, score_frames=score
            ),
        )


def infer(net, row):
    frames = [[(*p, False) for p in f] for f in row["frames"]]
    record = encode(row["camera"], row["frame_times_s"], frames, row.get("people"))
    pred = predict_record(net, record)
    events = sorted(decode(record, pred), key=lambda e: e["time_s"])
    output = dict(
        id=row["id"],
        events=events,
        live=pred["events"][:, 2].tolist(),
        candidates=[xy[np.isfinite(xy[:, 0])].tolist() for xy in record["pixels"]],
        association=pred["association"].tolist(),
    )
    return output, shots(row["id"], row["camera"], record, pred, events)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("weights", "streams", "predictions", "shots"):
        p.add_argument(name, type=Path)
    p.add_argument("--motion", action="store_true", help="Required for arm G")
    a = p.parse_args()
    torch.set_float32_matmul_precision("high")
    model = Rally(a.motion).cuda()
    model.load_state_dict(torch.load(a.weights, weights_only=True))
    with a.predictions.open("x") as out, a.shots.open("x") as stage:
        for row in rows(a.streams):
            result, cases = infer(model, row)
            print(json.dumps(result, allow_nan=False), file=out)
            for case in cases:
                print(json.dumps(case, allow_nan=False), file=stage)
