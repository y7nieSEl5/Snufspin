"""Measure replayable WASB miss and wrong-track runs on labeled training clips."""

import argparse
import csv
import json
import math
from pathlib import Path

from score import read_rows


def extract(rows, clips, min_error_px):
    gaps, wrong = [], []
    for row in rows:
        samples = {s["time_s"]: s["pixel"] for s in row["samples"]}
        times = row["frame_times_s"]
        size = row["camera"]["image_size_px"]
        with (clips / f"{row['id']}.labels.csv").open(newline="") as stream:
            labels = {int(Path(r["file name"].strip()).stem): r for r in csv.DictReader(stream)}
        step = (times[-1] - times[0]) / max(1, len(times) - 1)
        gap_start = None
        run = []
        for i in range(len(times) + 1):
            label = labels.get(i)
            visible = label is not None and label["visibility"].strip() == "1"
            observed = samples.get(times[i]) if i < len(times) else None
            if visible and observed is None:
                if gap_start is None:
                    gap_start = times[i]
            elif gap_start is not None:
                stop = times[i] if i < len(times) else times[-1] + step
                gaps.append(dict(duration_s=stop - gap_start))
                gap_start = None
            if visible and observed is not None:
                truth = [float(label[k]) for k in ("x-coordinate", "y-coordinate")]
                if math.dist(observed, truth) >= min_error_px:
                    run.append((times[i], [(a - b) / w for a, b, w in zip(observed, truth, size)]))
                    continue
            if run:
                wrong.append(dict(samples=[(t - run[0][0], offset) for t, offset in run]))
                run = []
    return dict(gaps=gaps, wrong_runs=wrong)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--min-error-px", type=float, default=20.)
    args = parser.parse_args()
    print(json.dumps(extract(read_rows(args.training), args.labels, args.min_error_px),
                     indent=2, allow_nan=False))
