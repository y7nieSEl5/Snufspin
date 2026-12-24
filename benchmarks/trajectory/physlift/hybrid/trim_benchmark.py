"""Replay development scores. Run from a directory containing the staged JSON files."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

from trim_hits import select, windows


def read(path):
    return json.loads(Path(path).read_text())


def duration(clock):
    return 2 * clock[-1] - clock[-2]


def load(root):
    peaks = Path("oof-peaks.json")
    assert hashlib.sha256(peaks.read_bytes()).hexdigest() == (
        "61829ed97109686861e47bc7b789dca8df074db17d9c7146b4412157634fcd25")
    refs = read(root / "meta.json")["refs"]
    with (root / "live.jsonl").open() as f:
        ends = {r["id"][:-5]: duration(r["frame_times_s"])
                for r in map(json.loads, f) if r["id"].endswith("-base")}
    data = {}
    for key, (truth, scores) in read(peaks).items():
        ref = refs[key]
        assert set(truth) <= set(ref["truth"])
        data[key] = (ends[key], truth, scores, ref.get("live_s", []), ref["unknown_s"])
    assert len(data) == 29 and sum(len(v[1]) for v in data.values()) == 690
    replay = {}
    for key, row in read("predictions.json").items():
        clock = read(key + ".json")
        ref = read("reviewed.json")[key]
        assert clock["video_sha256"] == ref["video_sha256"] == row["video_sha256"]
        times = clock["times"]
        replay[key] = (duration(times), [times[i] for i in ref["hit_frames"]],
                       [(t, 1) for t in row["hybrid"]], [], [])
    return data, replay


def measure(row, policy, singleton=None):
    end, truth, scores, live, unknown = row
    cutoff, before, after, gap = policy
    hits = select({"hit_peaks": scores}, cutoff, singleton, before + after + gap)
    keep = windows(hits, end, before, after, gap)

    def covered(a, b):
        return any(l <= max(0, a) and min(end, b) <= r for l, r in keep)

    def overlap(spans):
        return sum(max(0, min(b, r) - max(a, l)) for a, b in spans for l, r in keep)

    saved = end - sum(b - a for a, b in keep)
    c = Counter(seconds=end, saved=saved, joins=len(keep)-1, empty=int(not hits),
                marks=len(truth), kept=sum(covered(t, t) for t in truth),
                margin=sum(covered(t-1, t+1) for t in truth))
    if live:
        spans = sorted(live + unknown)
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
        active = sum(b-a for a, b in live)
        dead = end - active - sum(b-a for a, b in unknown)
        c.update(live=active, retained=overlap(live), dead=dead,
                 removed=dead - (end - saved - overlap(live) - overlap(unknown)),
                 spans=len(live), full=sum(covered(a, b) for a, b in live))
        for a, b in live:
            marks = [t for t in truth if a <= t < b]
            if marks:
                c.update(marked=1, intact=int(covered(min(marks), max(marks))),
                         missed=int(not any(covered(t, t) for t in marks)))
    return c, keep


def total(data, policy, singleton=None):
    result = Counter()
    for row in data.values():
        result.update(measure(row, policy, singleton)[0])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--detail", type=float, nargs=4, metavar=("P", "PRE", "POST", "GAP"))
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--singleton", type=float, help="Apply to --detail replay")
    args = parser.parse_args()
    if args.singleton is not None and not args.detail:
        parser.error("--singleton requires --detail")
    data, replay = load(args.root)
    if args.detail:
        policy = args.detail
        for key, row in (data | replay).items():
            if key in replay and (policy[0] != .86 or args.singleton is not None):
                continue
            c, keep = measure(row, policy, args.singleton)
            lost = [t for t in row[1] if not any(a <= t <= b for a, b in keep)]
            print(key, dict(c), lost, keep if key in replay else "")
        print("pooled", dict(total(data, policy, args.singleton)))
        return
    if args.oracle:
        data = {k: (end, truth, [(t, 1) for t in truth], live, unknown)
                for k, (end, truth, _, live, unknown) in data.items()}
        print(dict(total(data, (1, 2, 2.2, 2.5))))
        return
    writer = None
    for policy in product((.09, .2, .4, .5, .6, .75, .86, .92), (1.2, 1.5, 2, 2.5, 3),
                          (1.5, 2.2, 2.5, 3), (0, 1, 2.5, 4)):
        c = total(data, policy)
        if writer is None:
            writer = csv.writer(sys.stdout, lineterminator="\n")
            writer.writerow(["p", "pre", "post", "gap", *c])
        writer.writerow([*policy, *(round(x, 4) for x in c.values())])


if __name__ == "__main__":
    main()
