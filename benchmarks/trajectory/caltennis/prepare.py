"""Freeze stereo references and independent inputs for the two inference CLIs."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .alignment import lock_clock, retime, source_clock
from .geometry import (background_features, calibration, camera_shift, check_frames,
                       sideline_calibration, triangulate)
from .reference import airborne, matched, segments
from .sessions import ALL_SESSIONS, SIDELINE, SURVEY, select_sessions
from ..two_arc.ode_benchmark import measured


def dumps(value):
    return json.dumps(value, default=lambda x: x.tolist(), allow_nan=False)


def setup(day, survey, tracks):
    split, rough, starts = ALL_SESSIONS[day]
    cameras, marks, shifts, residuals, corners = [], [], {}, [], []
    checks = {}
    for side in "WE":
        name = day + side
        raw = json.loads((survey / f"{name}.json").read_text())
        images = {t: cv2.imread(str(survey / f"{name}-{t}.jpg"), cv2.IMREAD_GRAYSCALE)
                  for t in starts}
        if any(image is None for image in images.values()):
            raise ValueError(f"incomplete survey for {name}")
        anchor = starts[len(starts) // 2] if day in SIDELINE else SURVEY[day][0]
        first = background_features(images[anchor])
        shifts[name] = {t: camera_shift(first, background_features(image)) for t, image in images.items()}
        if max(shifts[name].values()) > 7:
            raise ValueError(f"mount moved in {name}")
        if day in SIDELINE:
            camera, error, crossing, checks[name] = sideline_calibration(images, raw, name)
            corner = max(c["fitted_px"] for c in checks[name].values())
        else:
            camera, error, crossing, corner = calibration([images[t] for t in SURVEY[day]], raw, name)
            checks[name] = check_frames(images, raw, camera)
        corners.append(corner)
        cameras.append(camera)
        residuals.append(error)
        marks.append(crossing[None])
    xyz, angle, error = triangulate(cameras, *marks)
    if not (abs(xyz[0, 2]) < 0.03 and angle[0] >= 27 and error[0] < 5):
        raise ValueError(f"failed static check for {day}")
    windows = {t: [np.load(tracks / f"{day}{s}-{t}-90.npy") for s in "WE"] for t in starts}
    timing = {}
    if day in SIDELINE:
        for j, side in enumerate("WE"):
            with np.load(survey / f"{day}{side}-clock.npz") as data:
                times, info = source_clock(data["timestamps_s"], int(data["frames"]), float(data["fps"]))
            timing[side] = info
            for pair in windows.values():
                pair[j] = retime(pair[j], times, info["encoded_fps"])
    clock = lock_clock(cameras, windows, rough)
    if timing:
        clock["source_mapping"] = timing
    if clock["heldout_median_ms"] >= 3 or max(clock["leave_window_out_shift_ms"].values()) >= 3:
        raise ValueError(f"insufficient clock repeatability for {day}")
    for west, east in windows.values():
        east[:, 0] = (east[:, 0] - clock["offset_s"]) / (1 + clock["drift"])
    audit = dict(split=split, cameras=cameras, paint_median_px=residuals, corner_error_px=corners,
                 survey_shift_px=shifts, frame_corners=checks,
                 static_crossing_xyz_m=xyz[0], static_pixels=marks,
                 static_reprojection_px=error[0], clock=clock)
    return windows, audit


def export_shot(day, start, tracks, cameras, params, pre, post):
    """The stereo segment defines the clip boundaries. Each view keeps its raw track."""
    origin = pre[0, 0] - 0.009
    points = np.vstack((pre, post))
    end = points[-1, 0] + 0.009
    month = {"23": "jan", "24": "feb", "25": "feb", "26": "feb", "27": "feb"}.get(day, "mar")
    key = f"{month}{day}-{round(1000 * origin)}"
    timeline = [dict(frame=i, time_s=t - origin) for i, t in enumerate(points[:, 0])]
    inputs, views = [], []
    for index, (track, camera) in enumerate(zip(tracks, cameras)):
        in_frame = np.all((track[:, 1:] >= 0) & (track[:, 1:] < camera["image_size_px"]), axis=1)
        raw = track[in_frame & (track[:, 0] >= origin) & (track[:, 0] <= end)]
        if len(raw) < 2:
            raise ValueError(f"missing input in {key}")
        detections = [dict(time_s=t - origin, pixel=[x, y]) for t, x, y in raw]
        inputs.append(dict(id=key + "-" + "WE"[index],
                           input=dict(camera=camera, detections=detections,
                                      duration_s=end - origin, score_frames=timeline)))
        if params is not None:
            column = 6 + 2 * index
            samples = [measured(row[0] - origin, row[column:column+2], 1.) for row in points]
            views.append(dict(camera=camera, incoming=samples[:len(pre)], outgoing=samples[len(pre):]))
    reference = dict(id=key, day=day, window=start, west_start_s=origin,
                     time_s=points[:, 0] - origin, xyz_m=points[:, 1:4], incoming=len(pre),
                     ray_angle_deg=points[:, 4], reprojection_px=points[:, 5])
    joint = None
    if params is not None:
        reference.update(bounce_s=params[0] - origin, contact_m=params[1:4])
        seed = dict(time_s=params[0] - origin, landing_xy_m=params[1:3],
                    incoming_velocity_m_s=params[4:7], outgoing_velocity_m_s=params[7:10],
                    spin_rad_s=[0., 0.], depth_m=None)
        joint = dict(id=key, seed=seed, views=views)
    return inputs, reference, joint


def prepare_session(day, survey, tracks):
    windows, audit = setup(day, survey, tracks)
    paired, partial = [], []
    for start, tracks in windows.items():
        points = matched(audit["cameras"], *tracks)
        bounces = list(segments(points))
        for params, pre, post in bounces:
            paired.append(export_shot(day, start, tracks, audit["cameras"], params, pre, post))
        for pre in airborne(points, bounces):
            partial.append(export_shot(day, start, tracks, audit["cameras"], None, pre, pre[:0]))
    # Sample by physical shot before expanding camera views. Cap each recording's
    # contribution so long drills in one session cannot dominate the benchmark.
    rng = np.random.default_rng(731 + int(day))
    rng.shuffle(paired)
    rng.shuffle(partial)
    audit.update(bounce_candidates=len(paired), airborne_candidates=len(partial))
    chosen = paired[:50] + partial[:min(20, max(0, 50 - len(paired)))]
    audit.update(selected=len(chosen), selected_bounces=min(50, len(paired)))
    chosen.sort(key=lambda shot: shot[1]["west_start_s"])
    for (_, prev, _), (_, current, _) in zip(chosen, chosen[1:]):
        if prev["west_start_s"] + prev["time_s"][-1] >= current["west_start_s"]:
            raise ValueError(f"overlapping physical shots {prev['id']} and {current['id']}")
    return chosen, audit


def write_cohort(path, splits):
    """Keep a small identity check in git even when full reference tracks are local."""
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["split", "id", "window_s", "incoming", "outgoing"])
        for split, refs in splits.items():
            for key, ref in refs.items():
                writer.writerow([split, key, ref["window"], ref["incoming"],
                                 len(ref["time_s"]) - ref["incoming"]])


def truncated_pair(inputs, ref):
    """Replay a measured bounce as two one-view forecasts ending 100 ms early."""
    cutoff = ref["bounce_s"] - 0.100
    count = int(np.searchsorted(ref["time_s"], cutoff, side="right"))
    if count < 4:
        return None
    target = dict(ref, incoming=count, forecast_contact_m=ref["contact_m"])
    del target["bounce_s"], target["contact_m"]
    for key in ("time_s", "xyz_m", "ray_angle_deg", "reprojection_px"):
        target[key] = ref[key][:count]
    clips = []
    for row in inputs:
        track = row["input"]
        detections = [p for p in track["detections"] if p["time_s"] <= cutoff]
        if len(detections) < 4:
            return None
        observed = dict(track, detections=detections, duration_s=detections[-1]["time_s"],
                        score_frames=track["score_frames"][:count])
        clips.append(dict(id=row["id"], input=observed))
    return clips, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey", type=Path)
    parser.add_argument("tracks", type=Path)
    parser.add_argument("output", type=Path)
    select_sessions(parser)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir()
    audits = {}
    splits = {}
    for split in dict.fromkeys(partition for partition, _, _ in args.sessions.values()):
        shots = []
        for day, (partition, _, _) in args.sessions.items():
            if partition != split:
                continue
            entries, audit = prepare_session(day, args.survey, args.tracks)
            audits[day] = audit
            shots.extend(entries)
            print(day, audit["selected"], "shots including", audit["selected_bounces"],
                  "bounces, median clock residual", round(audit["clock"]["heldout_median_ms"], 2),
                  "ms", flush=True)
        references = {ref["id"]: ref for _, ref, _ in shots}
        if len(references) != len(shots):
            raise ValueError("duplicate shot ID")
        splits[split] = references
        (args.output / f"{split}-reference.json").write_text(dumps(references))
        (args.output / f"{split}-inputs.jsonl").write_text(
            "".join(dumps(row) + "\n" for inputs, _, _ in shots for row in inputs))
        (args.output / f"{split}-joint.json").write_text(
            dumps([joint for _, _, joint in shots if joint is not None]))
        if split in ("holdout", "blind"):
            partial = [pair for inputs, ref, _ in shots if "bounce_s" in ref
                       if (pair := truncated_pair(inputs, ref)) is not None]
            (args.output / "truncated-reference.json").write_text(
                dumps({ref["id"]: ref for _, ref in partial}))
            (args.output / "truncated-inputs.jsonl").write_text(
                "".join(dumps(row) + "\n" for inputs, _ in partial for row in inputs))
    (args.output / "audit.json").write_text(dumps(audits))
    write_cohort(args.output / "cohort.csv", splits)


if __name__ == "__main__":
    main()
