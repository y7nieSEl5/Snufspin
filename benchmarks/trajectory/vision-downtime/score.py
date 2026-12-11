"""Score interval unions by elapsed time and strict majorities of reviewed spans."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys


def union(spans, duration):
    result = []
    for a, b in sorted(spans):
        if not (math.isfinite(a) and math.isfinite(b) and a < b):
            raise ValueError(f"Invalid interval {a}, {b}")
        a, b = max(a, 0.), min(b, duration)
        if a >= b:
            continue
        if result and a <= result[-1][1]:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def states(downtime, duration):
    cursor = 0.
    for a, b in union(downtime, duration):
        if cursor < a:
            yield "live", cursor, a
        yield "downtime", a, b
        cursor = b
    if cursor < duration:
        yield "live", cursor, duration


def compare(clip, method, record):
    end = record["duration_s"]
    kept = union(record["live_s"][method], end)
    for state, a, b in states(record["downtime_s"], end):
        live = math.fsum(max(0., min(b, y) - max(a, x)) for x, y in kept)
        seconds = b - a
        correct = live if state == "live" else seconds - live
        yield dict(method=method, clip=clip, state=state, start_s=a, end_s=b,
                   seconds=seconds, correct_s=correct, fraction=correct / seconds,
                   majority=correct > seconds / 2 + 1e-9)


def summarize(rows, method, clip):
    result = dict(method=method, clip=clip)
    for state in ("live", "downtime"):
        spans = [r for r in rows if r["state"] == state]
        total = sum(r["seconds"] for r in spans)
        seconds = sum(r["correct_s"] for r in spans)
        result.update({state + "_s": total, state + "_correct_s": seconds,
                       state + "_fraction": seconds / total if total else None,
                       state + "_majorities": sum(r["majority"] for r in spans),
                       state + "_intervals": len(spans)})
    return result


def score(records, details=False):
    methods = next(iter(records.values()))["live_s"].keys()
    if any(r["live_s"].keys() != methods for r in records.values()):
        raise ValueError("All clips must contain the same methods, including empty predictions")
    for method in methods:
        pooled = []
        for clip, record in records.items():
            rows = list(compare(clip, method, record))
            if details:
                yield from rows
            else:
                yield summarize(rows, method, clip)
            pooled.extend(rows)
        if not details:
            yield summarize(pooled, method, "all")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("intervals", type=Path, nargs="?", default=Path(__file__).with_name("intervals.json"))
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    data = list(score(json.loads(args.intervals.read_text()), args.details))
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in data:
        writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
