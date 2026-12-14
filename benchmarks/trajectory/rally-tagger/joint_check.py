"""Compare all arms on identical unseen synthetic contacts, including short shots."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from activity_data import observations, training_masks
from frame_score import peaks
from joint_eval import models_for
from joint_frames import REAL, predict
from score import match_pairs, read_rows


def check(source):
    masks = training_masks(REAL)
    rng = np.random.default_rng(704)
    models = {arm: models_for(arm, [801, 802]) for arm in ("base", "events", "mix", "noise", "cal")}
    totals = Counter()
    scores = {k: Counter() for k in models}
    for row in read_rows(source):
        inputs = observations(row, masks, rng)
        times = []
        groups = []
        for j, e in enumerate(row["events"]):
            if e["kind"] != "hit":
                continue
            times.append(e["time_s"])
            tags = ["all"]
            if e.get("drop_shot"):
                tags.append("drop")
            if (
                j >= 2
                and row["events"][j - 2].get("drop_shot")
                and row["events"][j - 1]["kind"] == "bounce"
                # Exclude opening contacts in a new point.
                and not any(
                    row["events"][j - 2]["time_s"] < t <= e["time_s"] and state != "rally"
                    for t, state in row["states"]
                )
            ):
                tags.append("reply")
            if abs(e["position_m"][0] - 23.77 / 2) <= 3:
                tags.append("near")
            groups.append(tags)
            totals.update(tags)
        for arm, nets in models.items():
            frame, _ = predict(nets, dict(inputs, video_sha256=None))
            calls = [t for t, p in peaks(frame, 0, 0.55)]
            scores[arm]["calls"] += len(calls)
            for i, _ in match_pairs(times, calls, 0.10):
                scores[arm].update(groups[i])
    print("labels", dict(totals))
    for arm, v in scores.items():
        print(arm, dict(v), "F1", round(2 * v["all"] / (totals["all"] + v["calls"]), 4))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    check(p.parse_args().source)
