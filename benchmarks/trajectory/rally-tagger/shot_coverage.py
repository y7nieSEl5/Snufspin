"""Measure the emitted contacts. Inputs are synthetic activity sessions only."""

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

from score import read_rows

HALF = 23.77 / 2
SERVICE = 6.40


def audit(rows):
    bands = defaultdict(Counter)
    counts = Counter()
    for row in rows:
        state = iter(row["states"])
        transition = next(state, None)
        last = {}
        previous = None
        bounces = 0
        for event in row["events"]:
            t = event["time_s"]
            while transition and transition[0] <= t:
                if transition[1] in ("idle", "carry", "pass", "loose", "dribble", "serve"):
                    last.clear()
                    previous = None
                    bounces = 0
                transition = next(state, None)
            x, y, z = event["position_m"]
            distance = abs(x - HALF)
            if event["kind"] == "bounce":
                if bounces == 0 and previous:
                    counts["first_bounce"] += 1
                    counts["short"] += int(distance <= 3)
                    counts["short_nonserve"] += int(distance <= 3 and previous != "serve")
                    counts["nonserve"] += int(previous != "serve")
                bounces += 1
                continue
            if event["kind"] != "hit":
                continue
            side = x < HALF
            if previous is None:
                # In these trajectories groundstroke launch heights overlap serve heights.
                # A serve has a scheduled toss immediately preceding its opening contact.
                kind = (
                    "serve"
                    if any(
                        s == "serve" and i + 1 < len(row["states"]) and row["states"][i + 1][0] == t
                        for i, (_, s) in enumerate(row["states"])
                    )
                    else "feed"
                )
            else:
                kind = ("volley", "ground", "delayed")[min(bounces, 2)]
            if side in last:
                a, b, u = last[side]
                span = math.hypot(x - a, y - b)
                counts["repeat"] += 1
                counts["long_move"] += int(span > 2.5 + 7 * (t - u))
            last[side] = (x, y, t)
            bands[kind][
                "behind"
                if distance > HALF
                else "back"
                if distance > SERVICE
                else "box"
                if distance > 3
                else "net"
            ] += 1
            counts["hits"] += 1
            counts["drop"] += int(event.get("drop_shot", False))
            counts["low_return"] += int(kind == "ground" and z < 0.55)
            previous = kind
            bounces = 0
    return {
        k: [sum(v.values()), *[v[b] for b in ("behind", "back", "box", "net")]]
        for k, v in bands.items()
    }, dict(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    print(audit(read_rows(p.parse_args().source)))
