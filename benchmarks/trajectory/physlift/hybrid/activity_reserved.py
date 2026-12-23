"""Frozen P-fold pair on the March 22 review, using the auxiliary full-frame detector."""

import csv
from pathlib import Path

import numpy as np

import compete
from activity_context import activity, save
from data import TAG, read, rows
from features import RATE, encode_path
from holdout_score import SEEDS, archive, model_pair
from prepare_gate import bodies
from tracks import pack, store


def inputs(row):
    key = row["id"]
    pose, raw = (read(Path(key + suffix)) for suffix in (".pose", ".json"))
    assert pose["video_sha256"] == raw["video_sha256"] == row["video_sha256"]
    t = np.asarray(row["frame_times_s"])
    np.testing.assert_allclose(t, pose["timestamps_s"][: len(t)], rtol=0, atol=1e-6)
    frames = [[(*p, 0, False) for p in f] for f in raw["blobs"][: len(t)]]
    body = bodies(pose, row, t)
    grid, chunks = pack(row["camera"], t, frames, body)
    clock = np.array([s["time_s"] for s in row["samples"]])
    xy = [s["pixel"] for s in row["samples"]]
    anchor = encode_path(row["camera"], clock, xy, grid, bodies(pose, row, clock))
    name = "paths-" + key
    store(
        name,
        grid,
        chunks,
        np.full((len(grid), 2), -1),
        np.zeros(len(grid), bool),
        anchor,
    )
    save(name, np.full(len(grid), -1), np.full(len(grid), np.nan), activity(pose, grid))
    return grid


def evaluate():
    scorer = archive()
    models = [model_pair("p", s)[1] for s in SEEDS]
    with open("activity.csv") as f:
        cut = next(
            float(r["threshold"])
            for r in csv.DictReader(f)
            if (r["mode"], r["model"], r["group"]) == ("pooled", "anchored", "p")
        )
    result = []
    for row in rows(TAG / "abcd/reviewed-final/test.jsonl"):
        grid = inputs(row)
        trace = {}
        frame = compete.predict(models, row["id"], trace)
        times = np.asarray([t for t, _ in scorer.peaks(frame, 0, cut)])
        quiet = np.zeros(len(grid), bool)
        for a, b in row["downtime_s"]:
            quiet |= (grid >= a + 0.15) & (grid < b - 0.15)
        hits = [
            e["time_s"]
            for e in row["events"]
            if e["kind"] == "hit" and e.get("uncertain_s") is None
        ]
        near = np.zeros(len(grid), bool)
        for h in hits:
            near |= abs(grid - h) <= 0.25
        near &= ~quiet
        result.append(
            dict(
                key=row["id"],
                threshold=cut,
                quiet_seconds=quiet.sum() / RATE,
                quiet_calls=quiet[np.rint(times * RATE).astype(int)].sum(),
                quiet_live_fraction=(trace["live"][quiet] >= 0.5).mean(),
                hit_vicinity_seconds=near.sum() / RATE,
                hit_vicinity_live_fraction=(trace["live"][near] >= 0.5).mean()
                if near.any()
                else "",
            )
        )
    with open("activity_reserved.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    evaluate()
