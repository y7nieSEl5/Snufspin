"""Score identical labeled frames at the original WASB false-positive budget."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from snufspin.recovery import recover


def labels_for(name, root, track):
    labels = {}
    csv_path = root / (name + ".labels.csv")
    if csv_path.exists():
        with csv_path.open() as stream:
            for i, row in enumerate(csv.DictReader(stream)):
                if int(Path(row["file name"].strip()).stem) != i:
                    raise ValueError("CSV frame order mismatch")
                visibility = int(row["visibility"])
                if visibility == 1:
                    labels[i] = float(row["x-coordinate"]), float(row["y-coordinate"])
                elif visibility == 0:
                    labels[i] = None
        if i + 1 != track["frame_count"]:
            raise ValueError("CSV length mismatch")
        return labels

    files = [root / (name + ".json")]
    if name.startswith("amateur-"):
        folder = Path("benchmarks/tracking") / name.removeprefix("amateur-")
        files = [folder / "review.json", folder / "control-review.json"]
    for file in files:
        review = json.loads(file.read_text())
        if review["video_sha256"] != track["video_sha256"]:
            raise ValueError(f"Video mismatch for {name}")
        for point in review["corrections"]:
            i = point["frame"]
            if i in labels or abs(track["timestamps_s"][i] - point["timestamp_s"]) > 1e-6:
                raise ValueError(f"Duplicate or misaligned label for {name} frame {i}")
            if point["status"] == "visible":
                labels[i] = point["x_px"], point["y_px"]
            elif point["status"] == "hidden":
                labels[i] = None
            else:
                raise ValueError("Unknown visibility")
    return labels


def score(track, labels, radius):
    points = {p["frame"]: (p["x_px"], p["y_px"]) for p in track["ball_track"]}
    counts = Counter(visible=0, absent=0, correct=0, wrong=0, false_alarm=0)
    for i, xy in labels.items():
        if xy is None:
            counts["absent"] += 1
            counts["false_alarm"] += int(i in points)
        else:
            counts["visible"] += 1
            if i in points:
                counts["correct" if math.dist(points[i], xy) <= radius else "wrong"] += 1
    return counts


def benchmark(cache, labels, radius, baseline=None):
    totals = {}
    clips = {}
    for file in sorted(cache.glob("*.json")):
        data = json.loads(file.read_text())
        track = data["track"]
        if baseline and track != json.loads((baseline / file.name).read_text()):
            raise ValueError(f"Baseline differs on {file.name}")
        cohort = "broadcast" if file.stem.startswith("game") else (
            "amateur" if file.stem.startswith("amateur-") else "additional")
        truth = labels_for(file.stem, labels, track)
        if not truth:
            raise ValueError(f"No labels for {file.name}")
        runs = {"wasb": track}
        for threshold in range(10, 51, 5):
            runs[f"{threshold / 100:.2f}"] = recover(**data, min_peak=threshold / 100)
        clips[file.stem] = {"video_sha256": track["video_sha256"], "runs": {}}
        group = totals.setdefault(cohort, {})
        for key, result in runs.items():
            counts = score(result, truth, radius)
            clips[file.stem]["runs"][key] = counts
            group.setdefault(key, Counter()).update(counts)
    if not clips:
        raise ValueError("Empty cache")
    return dict(radius_px=radius, totals=totals, clips=clips)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--radius", type=float, default=12)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.cache, args.labels, args.radius, args.baseline), indent=2))
