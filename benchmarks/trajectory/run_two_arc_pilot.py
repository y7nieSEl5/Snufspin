"""Audit outbound WASB pixels and score four incoming-arc fits on fixed stereo samples."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from snufspin.bounce import fit_bounce_flight, fit_flight_with_bounce, outgoing_evidence
from snufspin.calibration import read_calibration
from snufspin.court import DOUBLES_WIDTH, LENGTH
from snufspin.flight import fit_flight
from snufspin.tracking import BallPoint, file_sha256, read_ball_track
from snufspin.video import probe_video

from .run_pilot import HERE, OUTPUT, PILOT, fit_bounce_arcs, read_json, write_json
from .run_stereo import average_speed, matched_track, score_track


def measure_outgoing(video, points, bounce):
    evidence = outgoing_evidence(video, points, bounce)
    marked_s = video.time_at(bounce)
    return {"bounce_frame": bounce, "window_last_frame": evidence.last_frame,
            "window_elapsed_s": video.time_at(evidence.last_frame) - marked_s,
            "observations": [{**asdict(point), "elapsed_s": video.time_at(point.frame) - marked_s}
                             for point in evidence.observed],
            "usable_frames": [point.frame for point in evidence.usable]}


def score_models(video, cameras, raw, flight, bounce, stereo):
    frames = stereo["shared_frames"]
    reference = {p["primary_frame"]: p for p in stereo["reference"]}
    times = np.array([video.time_at(frame) for frame in frames])
    if any(time != reference[frame]["time_s"] for frame, time in zip(frames, times)):
        raise ValueError("stereo reference uses different primary timestamps")
    truth = np.array([reference[frame]["xyz_m"] for frame in frames])
    reference_speed = average_speed(truth, times)
    start, end = flight["contact_frame"] + 1, bounce - 1
    hand = tuple(BallPoint(frame, x, y, "manual") for frame, x, y in flight["manual_centers"] if frame < bounce)
    report = {"frames": frames, "first_s": float(times[0]), "last_s": float(times[-1]),
              "reference_speed_kmh": reference_speed, "configurations": {}}
    court_flip = np.array([-1., -1., 1.])
    court_size = np.array([LENGTH, DOUBLES_WIDTH, 0.])
    center = cameras["supplied"].center
    for camera_name, camera in cameras.items():
        flip = np.linalg.norm(camera.center * court_flip + court_size - center) < np.linalg.norm(camera.center - center)
        configs = {}
        for source, points in (("wasb", raw), ("hand_picked", hand + tuple(p for p in raw if p.frame >= bounce))):
            baseline = fit_flight(video, camera, points, start, end)
            landing, arcs = fit_bounce_arcs(video, camera, points, baseline, bounce, compare=True)
            fixed = fit_bounce_flight(video, camera, points, start, end, bounce, fixed_time=True)
            free = fit_bounce_flight(video, camera, points, start, end, bounce)
            if fixed.track is not None and free.track is not None:
                for key in ("incoming_fit_frames", "outgoing_candidate_frames", "bounce_seed_pixel"):
                    if fixed.diagnostics[key] != free.diagnostics[key]:
                        raise ValueError(f"time ablation used different {key}")
            methods = {}
            for name, track, diagnostics in (
                ("gravity_only", baseline.track, baseline.diagnostics),
                ("one_arc_fixed", arcs.get("bounce_constrained"), landing),
                ("two_arc_fixed", fixed.track, fixed.diagnostics),
                ("two_arc_free", free.track, free.diagnostics),
            ):
                if track is None:
                    methods[name] = {"status": "unresolved", "reason": diagnostics.get("comparison_reason", diagnostics.get("reason")),
                                     "fit": diagnostics}
                    continue
                positions = matched_track(track, flip)
                if not set(frames).issubset(positions):
                    methods[name] = {"status": "accepted_unscored", "reason": "stereo_frames_outside_fit_support",
                                     "missing_stereo_frames": [i for i in frames if i not in positions], "fit": diagnostics}
                    continue
                methods[name] = {"status": "scored", **score_track(positions, frames, truth, times, reference_speed),
                                 "fit": diagnostics}
            configs[source] = methods
        report["configurations"][camera_name] = configs
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stereo", type=Path, default=Path("outputs/trajectory-stereo/mar9/results.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = read_json(HERE / "pilot-flights.json")
    annotations = read_json(HERE / "pilot-review.json")["flights"]
    stereo = read_json(args.stereo)
    report = {"stereo_sha256": file_sha256(args.stereo), "outgoing_evidence": {}, "application": {}, "stereo": {}}
    for slug, group in manifest.items():
        clip = PILOT / slug
        video = probe_video(clip / "clean.mp4")
        track_path = clip / "track.json"
        if file_sha256(track_path) != group["track_sha256"]:
            raise ValueError(f"WASB track differs from the original pilot for {slug}")
        track = read_ball_track(video, read_json(track_path))
        cameras = {camera: read_calibration(video, read_json(OUTPUT / slug / f"{camera}.camera.json")).camera
                   for camera in ("supplied", "estimated")}
        for flight in group["flights"]:
            identifier = flight["id"]
            review = annotations[identifier]
            if review["bounce"]["status"] != "confirmed":
                raise ValueError(f"expected a confirmed bounce for {identifier}")
            bounce = review["bounce"]["frame"]
            flags = set(review["incorrect_frames"])
            points = tuple(p for p in track if p.provenance == "measured" and p.frame not in flags)
            report["outgoing_evidence"][identifier] = measure_outgoing(video, points, bounce)
            attempts = {}
            for name, camera in cameras.items():
                attempts[name] = {}
                for fixed in (True, False):
                    result = fit_flight_with_bounce(video, camera, points, flight["contact_frame"] + 1, bounce - 1,
                                                    bounce, fixed_time=fixed)
                    attempts[name]["fixed" if fixed else "free"] = result.diagnostics
            report["application"][identifier] = attempts
            if slug == stereo["pilot"] and identifier in stereo["shots"]:
                report["stereo"][identifier] = score_models(video, cameras, points, flight, bounce, stereo["shots"][identifier])
            print(identifier, len(report["outgoing_evidence"][identifier]["usable_frames"]), "outgoing points", flush=True)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
