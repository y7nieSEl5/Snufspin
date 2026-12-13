"""Join a completed seven-clip review to the original sc4 tracks for both trainers."""

import argparse
from bisect import bisect_right
import json
from pathlib import Path

from annotate import load_batch, require
from frame_data import KINDS, measured, read_json, sha256
from pilot import reviewed_labels

# Reserve dates promoted to training for this experiment only.
SPLITS = {"02_27_2026": "train", "03_06_2026": "train",
          "03_18_2026": "validation", "03_22_2026": "test"}


def supervise(samples, marks, times):
    hits = [m for m in marks if m["kind"] == "hit"]
    contacts = [times[m["frame"]] for m in hits]
    observed = {s["time_s"] for s in samples}
    for i, hit in enumerate(hits):
        if "onset" in hit:
            t = times[hit["onset"]]
            require(t in observed and t >= contacts[i] and
                    (i+1 == len(hits) or t < contacts[i+1]), "Invalid verified detection")
    for sample in samples:
        t = sample["time_s"]
        i = bisect_right(contacts, t) - 1
        if i < 0 or "onset" not in hits[i] or hits[i].get("uncertain"):
            continue
        sample["verified_onset"] = t == times[hits[i]["onset"]]
        if sample["verified_onset"]:
            sample["onset_offset_s"] = t - contacts[i]


def convert(root, key, clip, review):
    info = read_json(root / key / "info.json")
    track = read_json(root / key / "track.json")
    source, cal = info["source"], info["cal"]
    split = SPLITS[source["date"]]
    require(key.startswith({"validation": "val"}.get(split, split)) and clip["date"] == source["date"],
            f"{key} recording split mismatch")
    require(cal["annotation_file"].replace("/ ", "/") == source["video"]
            and cal["camera_model"] == "pinhole" and not cal["dist_coeffs"], "Camera mismatch")
    times = track["timestamps_s"]
    require(review["video_sha256"] == clip["video_sha256"] == track["video_sha256"]
            == sha256(root / key / "clip.mp4") and times == clip["times"]
            and review["frames"] == [0, len(times)-1], f"{key} incomplete or stale review")
    labels = reviewed_labels(key, review, times)
    marks = review["events"]
    require([m["frame"] for m in marks if m["kind"] == "hit"] == review["hit_frames"],
            "Inconsistent hit lists")
    samples = measured(track)
    if split != "test":
        points = {str(d["frame"]): [d["x_px"]/track["width"], d["y_px"]/track["height"]]
                  for d in track["ball_track"] if d["provenance"] == "measured"}
        require(points == clip["points"], "Reviewed WASB points changed")
        supervise(samples, marks, times)
    events = []
    for mark in marks:
        if mark["kind"] in KINDS:
            event = dict(kind=mark["kind"], time_s=times[mark["frame"]])
            if mark.get("uncertain"):
                event["uncertain_s"] = 0.1
            events.append(event)
    size = [track["width"], track["height"]]
    # Match pilot.py and court_commands.import_caltennis for 1088-line sources.
    scale = [track[k] / cal["image_shape"][k] for k in ("width", "height")]
    camera = dict(position_m=cal["t_c2w"], world_to_camera=cal["R_w2c"], image_size_px=size,
                  focal_px=[cal["K"][i][i] * s for i, s in enumerate(scale)],
                  principal_px=[(cal["K"][i][2] + 0.5) * s - 0.5 for i, s in enumerate(scale)])
    return split, dict(id=key, recording=source["date"], camera=camera, samples=samples,
                       frame_times_s=times, events=events, video_sha256=track["video_sha256"],
                       downtime_s=labels["downtime_s"],
                       coverage_s={kind: [[times[0], times[-1]]] for kind in KINDS})


def export(root, reviews, output):
    clips, _ = load_batch(root / "review")
    require(reviews.keys() == clips.keys(), "Review all seven clips")
    groups = {split: [] for split in set(SPLITS.values())}
    for key, clip in clips.items():
        split, row = convert(root, key, clip, reviews[key])
        groups[split].append(row)
    for split in ("train", "validation"):
        require(any(s.get("verified_onset") for row in groups[split] for s in row["samples"]),
                f"Need verified onsets for v3 in {split}")
    output.mkdir()
    for split, rows in groups.items():
        with (output / f"{split}.jsonl").open("x") as stream:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "reviewed", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    export(args.root, read_json(args.reviewed), args.output)
