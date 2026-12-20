"""Check every distinct weak-peak floor affecting any reviewed gap."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from benchmarks.recovery.score import labels_for, score
from snufspin.recovery import recover


def changes(data, labels):
    # The decoder never reuses recovered points. Evaluate each gap separately,
    # keeping the same original anchors and all its unreviewed interior frames.
    track, peaks = data["track"], data["peaks"]
    times = track["timestamps_s"]
    anchors = sorted(track["ball_track"], key=lambda p: p["frame"])
    ids = [p["frame"] for p in anchors]
    for j, (a, b) in enumerate(zip(ids, ids[1:])):
        if b == a + 1 or times[b] - times[a] > .4:
            continue
        gap_labels = {i: xy for i, xy in labels.items() if a < i < b}
        if not gap_labels:
            continue
        gap_peaks = [[]] * len(times)
        gap_peaks[a+1:b] = peaks[a+1:b]
        points = anchors[max(0, j-13):j+15]
        local = dict(track, ball_track=points)
        previous = Counter()
        floors = {p[2] for frame in peaks[a+1:b] for p in frame if .1 <= p[2] <= .5}
        for floor in sorted(floors, reverse=True):
            result = recover(local, gap_peaks, floor)
            counts = score(result, gap_labels, 12)
            current = Counter({k: counts[k] for k in ("correct", "wrong", "false_alarm")})
            delta = current.copy()
            delta.subtract(previous)
            yield floor, delta
            previous = current


def frontier(caches, labels):
    events = defaultdict(Counter)
    for cache in caches:
        for file in sorted(cache.glob("*.json")):
            data = json.loads(file.read_text())
            truth = labels_for(file.stem, labels, data["track"])
            for floor, delta in changes(data, truth):
                events[floor].update(delta)
    if not events:
        raise ValueError("No weak peaks in labeled gaps")
    counts = Counter(correct=0, wrong=0, false_alarm=0)
    rows = []
    for floor in sorted({.1, .5, *events}, reverse=True):
        counts.update(events[floor])
        rows.append(dict(min_peak=floor, **counts))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("caches", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(frontier(args.caches, args.labels), indent=2))
