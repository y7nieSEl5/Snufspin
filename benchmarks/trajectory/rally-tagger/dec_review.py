"""Apply the December reviewer's exclusions to the seven-clip autosave."""
import argparse
from collections import Counter
import json
from pathlib import Path

from annotate import review, load_batch, require
from caltennis_batch import convert
from frame_data import read_json


def prepare(root, session, output):
    clips, _ = load_batch(root / "review")
    require(session["videos"] == {k: v["video_sha256"] for k, v in clips.items()},
            "Mismatched December batch")
    rows = {"train": [], "validation": [], "test": []}
    for key, clip in clips.items():
        draft = session["clips"][key]
        marks = list(draft["marks"])
        end = {"train3": 4196, "train4": 1656}.get(key, len(clip["times"]))
        start = 272 if key == "train3" else 0
        if key in ("val1", "test2"):
            require(all(m["kind"] == "note" for m in marks), "Expected no play")
            marks = [dict(kind="dead", frame=0)]
        elif key == "train3":
            marks.insert(0, dict(kind="dead", frame=0))
        else:
            require(draft["done"], "Incomplete review")
        marks = [m for m in marks if m["frame"] < end]
        metadata = review(key, dict(done=True, marks=marks), clip)
        split, row = convert(root, key, clip, metadata)
        if key == "val1":
            # The reviewer explicitly confirmed this entire clip has no play.
            for sample in row["samples"]:
                sample["verified_onset"] = False
        times = row["frame_times_s"][:end]
        row["frame_times_s"] = times
        row["samples"] = [s for s in row["samples"] if times[start] <= s["time_s"] <= times[-1]]
        row["downtime_s"] = [[a, b] for a, b in row["downtime_s"] if a >= times[start]]
        for kind in row["coverage_s"]:
            # A hit and a bounce occurred off camera between these two marks.
            row["coverage_s"][kind] = ([[times[0], times[6795]], [times[6932], times[-1]]]
                                        if key == "train2" and kind in ("hit", "bounce")
                                        else [[times[start], times[-1]]])
        print(key, round(times[-1]-times[start], 2), Counter(e["kind"] for e in row["events"]))
        rows[split].append(row)
    output.mkdir()
    for split, group in rows.items():
        with (output / f"{split}.jsonl").open("x") as f:
            for row in group:
                print(json.dumps(row, allow_nan=False), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("session", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.root, read_json(args.session), args.output)
