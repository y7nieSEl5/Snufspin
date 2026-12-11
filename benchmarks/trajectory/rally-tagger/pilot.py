"""Export measured pilot tracks for zero-shot inference, with separate sparse marks."""

import argparse
import hashlib
import json
from pathlib import Path


def export(directory, source, manifest, clip, windows):
    provenance = json.loads((directory / "provenance.json").read_text())
    track_bytes = (directory / "track.json").read_bytes()
    if hashlib.sha256(track_bytes).hexdigest() != windows["track_sha256"]:
        raise ValueError(f"Unexpected track for {clip}")
    track = json.loads(track_bytes)
    if provenance["clip_sha256"] != track["video_sha256"]:
        raise ValueError("Track and excerpt hashes differ")
    row = manifest[provenance["source_sha256"]]
    cal = json.loads((source / row["calibration"]).read_text())
    if cal["annotation_file"] != row["video"] or cal["camera_model"] != "pinhole" or cal["dist_coeffs"]:
        raise ValueError("Expected the checked, undistorted pilot camera")
    # Same half-pixel resize convention as court_commands.import_caltennis.
    size = [track["width"], track["height"]]
    scale = [track[k] / cal["image_shape"][k] for k in ("width", "height")]
    camera = dict(position_m=cal["t_c2w"], world_to_camera=cal["R_w2c"], image_size_px=size,
                  focal_px=[cal["K"][i][i] * s for i, s in enumerate(scale)],
                  principal_px=[(cal["K"][i][2] + 0.5) * s - 0.5 for i, s in enumerate(scale)])
    times = track["timestamps_s"]
    samples = [dict(time_s=times[d["frame"]], pixel=[d["x_px"], d["y_px"]])
               for d in track["ball_track"] if d["provenance"] == "measured"]
    marks = [times[w["contact_frame"]] for w in windows["flights"]]
    return dict(id=clip, camera=camera, samples=samples), dict(id=clip, hits_s=marks, complete=False)


def reviewed_labels(name, review, times):
    """Translate disjoint inclusive frame ranges to half-open PTS intervals."""
    start, end = review["frames"]
    hits = review["hit_frames"]
    if hits != sorted(set(hits)) or any(not start <= f <= end for f in hits):
        raise ValueError(f"Invalid contact list for {name}")
    quiet = review.get("quiet_frames", [])
    previous = -1
    for first, last in sorted([review["frames"], *quiet]):
        if not previous < first <= last < len(times):
            raise ValueError(f"Invalid or overlapping frame ranges for {name}")
        previous = last

    def interval(first, last):
        stop = times[last + 1] if last + 1 < len(times) else times[last] + (times[last] - times[last - 1])
        return [times[first], stop]

    result = dict(id=name, complete=True, interval_s=interval(start, end),
                  quiet_s=[interval(*bounds) for bounds in quiet], hits_s=[times[f] for f in hits])
    # The full-clip reviewer includes downtime *inside* the scored interval.
    # Keep it separate from the older disjoint quiet-only addenda.
    if "downtime_frames" in review:
        previous = start - 1
        result["downtime_s"] = []
        for a, b in review["downtime_frames"]:
            if not previous < a <= b <= end or any(a <= f <= b for f in hits):
                raise ValueError(f"Invalid downtime for {name}")
            result["downtime_s"].append(interval(a, b))
            previous = b
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("caltennis", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reviewed", type=Path, help="Complete inclusive frame intervals to score")
    args = parser.parse_args()
    reviewed = json.loads(args.reviewed.read_text()) if args.reviewed else None
    here = Path(__file__).parent
    inventory = (here / "caltennis-split.jsonl").read_text().splitlines()
    manifest = {r["sha256"]: r for r in map(json.loads, inventory) if not r["duplicate_of"]}
    windows = json.loads((here.parent / "pilot-flights.json").read_text())
    args.output.mkdir()
    with (args.output / "inputs.jsonl").open("w") as tracks, (args.output / "marks.jsonl").open("w") as marks:
        for name in (reviewed if reviewed is not None else ("mar4", "oct2", "mar9")):
            data, labels = export(args.pilot / name, args.caltennis, manifest, name, windows[name])
            if reviewed is not None:
                review = reviewed[name]
                track = json.loads((args.pilot / name / "track.json").read_text())
                if review.get("video_sha256", track["video_sha256"]) != track["video_sha256"]:
                    raise ValueError(f"Annotation video mismatch for {name}")
                labels = reviewed_labels(name, review, track["timestamps_s"])
            print(json.dumps(data), file=tracks)
            print(json.dumps(labels), file=marks)
