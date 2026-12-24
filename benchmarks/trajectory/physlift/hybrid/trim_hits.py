"""Non-destructive edit decisions from frozen hit exports, in source seconds."""

import argparse
import json
import math
from pathlib import Path


def windows(hits, duration, before, after, merge):
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Expected positive duration")
    if not all(math.isfinite(v) and v >= 0 for v in (before, after, merge)) or before + after == 0:
        raise ValueError("Invalid padding or gap")
    keep = []
    for t in sorted(hits):
        if not 0 <= t <= duration:
            raise ValueError("Contact outside recording")
        start, end = max(0, t - before), min(duration, t + after)
        if keep and start - keep[-1][1] <= merge + 1e-9:
            keep[-1][1] = end
        else:
            keep.append([start, end])
    # An empty detector stream must never delete a whole recording.
    if not keep:
        return [[0, duration]]
    if keep[0][0] <= merge:
        keep[0][0] = 0
    if duration - keep[-1][1] <= merge:
        keep[-1][1] = duration
    return keep


def select(row, cutoff):
    if not 0 <= cutoff <= 1:
        raise ValueError("Invalid cutoff")
    if "hit_peaks" in row:
        return [t for t, p in row["hit_peaks"] if p >= cutoff]
    if row["threshold"] != cutoff:
        raise ValueError("Legacy export lacks hit_peaks. Use its original cutoff or rerun inference.")
    return row["hits_s"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("duration", type=float)
    parser.add_argument("--cutoff", type=float, default=.4)
    parser.add_argument("--before", type=float, default=2)
    parser.add_argument("--after", type=float, default=2.2)
    parser.add_argument("--merge", type=float, default=2.5)
    args = parser.parse_args()
    row = json.loads(args.export.read_text())
    hits = select(row, args.cutoff)
    keep = windows(hits, args.duration, args.before, args.after, args.merge)
    print(json.dumps(dict(video_sha256=row["video_sha256"], duration_s=args.duration,
                          keep_s=keep, cutoff=args.cutoff, no_hits=not hits)))
