"""Prepare automatic/reviewed Rust inputs and score first-bounce timing on the WASB pilot."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.trajectory.ad_representations import write_json
from benchmarks.trajectory.export_wasb_shot import export
from benchmarks.trajectory.run_pilot import HERE, OUTPUT, PILOT


def prepare(destination):
    destination.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((HERE / "pilot-flights.json").read_bytes())
    reviews = json.loads((HERE / "pilot-review.json").read_bytes())["flights"]
    rows = []
    for clip, info in manifest.items():
        track = json.loads((PILOT / clip / "track.json").read_bytes())
        camera = json.loads((OUTPUT / clip / "estimated.camera.json").read_bytes())
        clock = np.array(track["timestamps_s"])
        flights = info["flights"]
        for i, shot in enumerate(flights):
            hit = shot["contact_frame"]
            end = min(len(clock) - 1, int(np.searchsorted(clock, clock[hit] + 1.75)))
            if i + 1 < len(flights):
                end = min(end, flights[i + 1]["contact_frame"] - 1)
            auto = export(track, camera, hit, end, auto_bounce=True)
            event = auto["bounce_detection"]
            reviewed = reviews[shot["id"]]["bounce"]["frame"]
            manual = export(track, camera, hit, reviewed, bounce_frame=reviewed)
            for name, value in (("auto", auto), ("reviewed", manual)):
                write_json(destination / f"{shot['id']}-{name}.json", value)
            points = [p for p in track["ball_track"] if hit < p["frame"] <= end]
            pre = [p for p in points if p["frame"] <= reviewed]
            post = sorted((p for p in points if p["frame"] > reviewed and p["provenance"] == "measured"),
                          key=lambda p: p["frame"])
            sparse = []
            for n in (0, 1, 2):
                masked = dict(track, ball_track=pre + post[:n])
                sparse.append(export(masked, camera, hit, end, auto_bounce=True)["bounce_detection"]["status"])
            rows.append(dict(shot=shot["id"], search_end=end, reviewed=reviewed, detected=event.get("frame"),
                             error_frames=event["frame"] - reviewed if "frame" in event else None,
                             sparse_status=sparse))
    write_json(destination / "timing.json", rows)
    return rows


def compare_predictions(rows, predictions):
    from benchmarks.trajectory.run_stereo import average_speed, score_track

    modes = ("auto", "reviewed")
    counts = {mode: {"incoming_resolved": 0, "shared": 0} for mode in modes}
    stereo = json.loads(Path("outputs/trajectory-stereo/mar9/results.json").read_bytes())["shots"]
    results = {}
    for row in rows:
        shot = row["shot"]
        tracks = {}
        for mode in modes:
            output = json.loads((predictions / f"{shot}-{mode}.json").read_bytes())
            metric = output["metric_track"]
            counts[mode]["incoming_resolved"] += int(output["speed"] is not None)
            counts[mode]["shared"] += int(metric["method"] == "burn_two_arc_shared")
            tracks[mode] = {s["frame"]: [s["x_m"], s["y_m"], s["z_m"]] for s in metric["samples"]}
        if shot not in stereo:
            continue
        common = [r for r in stereo[shot]["reference"]
                  if all(r["primary_frame"] in track for track in tracks.values())]
        results[shot] = {"common_frames": len(common)}
        if len(common) >= 3:
            frames = [r["primary_frame"] for r in common]
            xyz = np.array([r["xyz_m"] for r in common])
            times = np.array([r["time_s"] for r in common])
            for mode in modes:
                fit = score_track(tracks[mode], frames, xyz, times, average_speed(xyz, times))
                results[shot][mode] = {k: fit[k] for k in ("position_rmse_m", "absolute_speed_error_kmh")}
    return {"coverage": counts, "paired_stereo": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--predictions", type=Path,
                        help="Score Rust outputs named SHOT-auto.json and SHOT-reviewed.json")
    args = parser.parse_args()
    rows = prepare(args.output)
    if args.predictions:
        write_json(args.output / "paired-inference.json", compare_predictions(rows, args.predictions))
    errors = [abs(row["error_frames"]) for row in rows if row["error_frames"] is not None]
    print(f"Detected {len(errors)}/{len(rows)}, {sum(e <= 1 for e in errors)} within one reviewed frame")
    print(f"Sparse controls with a detection: {sum(r['sparse_status'].count('observed') for r in rows)}/{3*len(rows)}")
