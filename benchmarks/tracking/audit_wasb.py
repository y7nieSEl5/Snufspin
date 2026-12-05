"""Measure gaps and localization errors in the frozen stride-1 WASB benchmark tracks."""

import json
from itertools import groupby
from math import hypot
from pathlib import Path
from statistics import quantiles

from snufspin.evaluation import evaluate_review
from snufspin.tracking import file_sha256, read_ball_track
from snufspin.video import probe_video


PILOT_DIR = Path("outputs/caltennis-pilot")
FLIGHTS = Path("benchmarks/trajectory/pilot-flights.json")
REVIEW = Path("benchmarks/trajectory/pilot-review.json")
STEREO_MARKS = Path("benchmarks/trajectory/mar9-stereo-marks.json")
AUDIT_LABELS = Path("benchmarks/tracking/wasb-audit-labels.json")
GRIDTRACKNET_VIDEOS = {
    "amateur-clay": "tennis-vision-clay-review/source.mp4",
    "amateur-grass": "tennis-vision-baseline/source.mp4",
    "amateur-hardcourt": "tennis-vision-hardcourt-review/source.mp4",
    "professional-clay": "fresh-tracking-review/clay/source.mp4",
    "professional-grass": "fresh-tracking-review/grass/source.mp4",
    "professional-hardcourt": "fresh-tracking-review/hardcourt/source.mp4",
}
SCOUT_DIR = Path("outputs/trajectory-stereo/mar9")
REVISION = "923462cacdeb3353b84ddebdedb3f4b7a8553b0f"
WEIGHTS_SHA256 = "9d391239ab10c733f8e5bfadf16ab72838e7a8ebc88e8ae2038501c03d42b4bb"


def read_json(path):
    return json.loads(path.read_bytes())


def load_track(track_path, video_path, expected_hash=None):
    track_sha256 = file_sha256(track_path)
    if expected_hash is not None and track_sha256 != expected_hash:
        raise ValueError(f"cached track hash mismatch for {track_path}")
    report = read_json(track_path)
    source = report["source"]
    if (
        source["engine"] != "wasb-tennis"
        or source["stride"] != 1
        or source["upstream_revision"] != REVISION
        or source["weights_sha256"] != WEIGHTS_SHA256
        or "experiment" in source
    ):
        raise ValueError(f"expected raw pinned stride-1 WASB data in {track_path}")

    video = probe_video(video_path)
    points = read_ball_track(video, report)
    if any(point.provenance != "measured" for point in points):
        raise ValueError(f"found a non-measured point in {track_path}")
    return video, report, {point.frame for point in points}, {
        "track": str(track_path),
        "track_sha256": track_sha256,
        "video": str(video_path),
        "video_sha256": report["video_sha256"],
        "size_px": [video.width, video.height],
    }


def distribution(values):
    if not values:
        return None
    percentiles = quantiles(values, n=100, method="inclusive") if len(values) > 1 else values * 99
    return {
        "min": round(min(values), 6),
        "p50": round(percentiles[49], 6),
        "p90": round(percentiles[89], 6),
        "p95": round(percentiles[94], 6),
        "max": round(max(values), 6),
    }


def consecutive_runs(frames):
    """Yield inclusive bounds of sorted, unique consecutive frames."""
    for _, group in groupby(enumerate(frames), key=lambda pair: pair[1] - pair[0]):
        run = [frame for _, frame in group]
        yield run[0], run[-1]


def elapsed_ms(times, first, last):
    return round(1000 * (times[last] - times[first]), 6)


def measure_gaps(name, times, measured, first, last):
    if not 0 <= first <= last < len(times):
        raise ValueError(f"invalid frame window {name}: {first}–{last}")
    gaps = []
    for start, end in consecutive_runs(frame for frame in range(first, last + 1) if frame not in measured):
        interior = start > first and end < last
        gaps.append({
            "frames": [start, end],
            "length_frames": end - start + 1,
            "touches_start": start == first,
            "touches_end": end == last,
            "duration_ms": elapsed_ms(times, start, end + 1) if end < last else None,
            "observation_spacing_ms": elapsed_ms(times, start - 1, end + 1) if interior else None,
        })
    return {"window": name, "frames": [first, last], "gaps": gaps}


def summarize_gaps(windows):
    gaps = [gap for window in windows for gap in window["gaps"]]
    interior = [gap for gap in gaps if not (gap["touches_start"] or gap["touches_end"])]
    lengths = [gap["length_frames"] for gap in gaps]
    return {
        "frames": sum(window["frames"][1] - window["frames"][0] + 1 for window in windows),
        "missing_frames": sum(lengths),
        "runs": len(gaps),
        "boundary_runs": len(gaps) - len(interior),
        "run_length_frames": distribution(lengths),
        "runs_at_least_frames": {n: sum(length >= n for length in lengths) for n in (2, 5, 10)},
        "missing_frames_in_runs_at_least": {
            n: sum(length for length in lengths if length >= n) for n in (2, 5, 10)
        },
        "interior_length_frames": distribution([gap["length_frames"] for gap in interior]),
        "interior_duration_ms": distribution([gap["duration_ms"] for gap in interior]),
        "interior_observation_spacing_ms": distribution([gap["observation_spacing_ms"] for gap in interior]),
    }


def visible_labels(times, centers):
    return [
        {"frame": frame, "timestamp_s": times[frame], "status": "visible", "x_px": x, "y_px": y}
        for frame, x, y in centers
    ]


def measure_errors(video, report, labels):
    by_frame = {point["frame"]: point for point in report["ball_track"]}
    results = evaluate_review(video, report, labels)["frames"]
    diagonal = hypot(video.width, video.height)
    for result, label in zip(results, labels["corrections"], strict=True):
        if result["error_px"] is not None:
            point = by_frame[result["frame"]]
            result.update({
                "dx_px": point["x_px"] - label["x_px"],
                "dy_px": point["y_px"] - label["y_px"],
                "error_pct_image_diagonal": 100 * result["error_px"] / diagonal,
            })
    return results


def summarize_errors(clips):
    frames = [frame for clip in clips for frame in clip["frames"]]
    visible = [frame for frame in frames if frame["label"] == "visible"]
    hidden = [frame for frame in frames if frame["label"] == "hidden"]
    scored = [frame for frame in visible if frame["has_position"]]
    distances = [frame["error_px"] for frame in scored]
    return {
        "visible": len(visible),
        "visible_without_position": len(visible) - len(scored),
        "hidden": len(hidden),
        "hidden_with_position": sum(frame["has_position"] for frame in hidden),
        "scored": len(scored),
        "error_px": distribution(distances),
        "error_pct_image_diagonal": distribution([frame["error_pct_image_diagonal"] for frame in scored]),
        "with_error_above_px": {n: sum(distance > n for distance in distances) for n in (5, 10, 20)},
    }


def add_errors(groups, group, clip, video, report, labels):
    frames = measure_errors(video, report, labels)
    groups.setdefault(group, []).append({"clip": clip, "frames": frames})
    return {frame["frame"]: frame for frame in frames}


def measure_wrong_runs(clip, case, times, measured, wrong_frames, scored_frames):
    if not set(wrong_frames) <= measured:
        raise ValueError(f"wrong track flags without a measured point in {case}")
    runs = []
    for first, last in consecutive_runs(sorted(set(wrong_frames))):
        offsets = [scored_frames[frame] for frame in range(first, last + 1) if frame in scored_frames]
        runs.append({
            "clip": clip,
            "case": case,
            "frames": [first, last],
            "length_frames": last - first + 1,
            "duration_ms": elapsed_ms(times, first, last + 1) if last + 1 < len(times) else None,
            "scored_offsets": offsets,
        })
    return runs


def audit():
    inputs = {}
    groups = {}
    errors = {}
    wrong_runs = []
    grid_windows = []
    for name, source in GRIDTRACKNET_VIDEOS.items():
        track = Path("outputs/wasb-comparison-mps") / name / "wasb.json"
        video, report, measured, inputs[name] = load_track(track, Path("outputs") / source)
        grid_windows.append(measure_gaps(name, video.timestamps_s, measured, 0, len(video.timestamps_s) - 1))
        if not name.startswith("amateur-"):
            continue
        surface = Path("benchmarks/tracking") / name.removeprefix("amateur-")
        failure = add_errors(errors, "gridtracknet_failure_review", name, video, report, read_json(surface / "review.json"))
        add_errors(errors, "gridtracknet_controls", name, video, report, read_json(surface / "control-review.json"))
        if name == "amateur-grass":
            # The historical clean-crop review identified the four hand/forearm selections.
            wrong_runs.extend(measure_wrong_runs(
                name, "grass-hand", video.timestamps_s, measured, [28, 29, 33, 35], failure
            ))
    groups["gridtracknet"] = grid_windows

    flight_manifest = read_json(FLIGHTS)
    review = read_json(REVIEW)["flights"]
    extra_labels = read_json(AUDIT_LABELS)
    stereo_marks = read_json(STEREO_MARKS)
    for name, clip in flight_manifest.items():
        directory = PILOT_DIR / name
        video, report, measured, inputs[name] = load_track(
            directory / "track.json", directory / "clean.mp4", clip["track_sha256"]
        )
        times = video.timestamps_s
        role = clip["role"]
        video_hash = report["video_sha256"]
        cases = {}
        if name == extra_labels["clip"]:
            if video_hash != extra_labels["video_sha256"]:
                raise ValueError("audit labels were made for a different cached video")
            cases = {case["flight"]: case for case in extra_labels["cases"]}
        groups.setdefault(f"caltennis_full_{role}", []).append(measure_gaps(name, times, measured, 0, len(times) - 1))
        windows = groups.setdefault(f"caltennis_flights_{role}", [])
        picked, bounces, targeted = [], [], []
        for flight in clip["flights"]:
            flight_id = flight["id"]
            assessment = review[flight_id]
            bounce = assessment["bounce"]
            if bounce["status"] != "confirmed":
                raise ValueError(f"expected reviewed bounce for {flight_id}")
            windows.append(measure_gaps(flight_id, times, measured, flight["contact_frame"] + 1, bounce["frame"] - 1))
            case = cases.get(flight_id, {})
            wrong = assessment["incorrect_frames"] + case.get("additional_wrong_frames", [])
            excluded = set(wrong) | set(case.get("replaces_pilot_centers", []))
            picked.extend(center for center in flight["manual_centers"] if center[0] not in excluded)
            bounces.append([bounce["frame"], bounce["x_px"], bounce["y_px"]])
            targeted.extend(case.get("centers_px", []))
        for sample, centers in (("picked_centers", picked), ("reviewed_bounces", bounces)):
            add_errors(errors, f"caltennis_{sample}_{role}", name, video, report, {
                "video_sha256": video_hash,
                "corrections": visible_labels(times, centers),
            })
        targeted_scores = {}
        if targeted:
            targeted_scores = add_errors(errors, "caltennis_targeted_audit", name, video, report, {
                "video_sha256": video_hash,
                "corrections": visible_labels(times, targeted),
            })
        for flight in clip["flights"]:
            flight_id = flight["id"]
            wrong = review[flight_id]["incorrect_frames"] + cases.get(flight_id, {}).get("additional_wrong_frames", [])
            wrong_runs.extend(measure_wrong_runs(name, flight_id, times, measured, wrong, targeted_scores))

        if name == stereo_marks["pilot"]:
            centers = [center for shot in stereo_marks["shots"] for center in shot["primary_marks"]]
            add_errors(errors, "caltennis_stereo_marks_sw", name, video, report, {
                "video_sha256": video_hash,
                "corrections": visible_labels(times, centers),
            })

    name = "mar9-se-scout"
    video, report, measured, inputs[name] = load_track(
        SCOUT_DIR / "secondary-scout.track.json", SCOUT_DIR / "secondary-scout.mp4"
    )
    frame_map = read_json(SCOUT_DIR / "secondary-frame-map.json")
    if len(frame_map) != len(video.timestamps_s) or any(b <= a for a, b in zip(frame_map, frame_map[1:])):
        raise ValueError("invalid Mar 9 scout frame map")
    clip_indexes = {source: clip for clip, source in enumerate(frame_map)}
    groups[name] = [
        measure_gaps(f"{name}-{first}-{last}", video.timestamps_s, measured, clip_indexes[first], clip_indexes[last])
        for first, last in consecutive_runs(frame_map)
    ]
    original = Path("data/caltennis/originals") / stereo_marks["secondary_video"]
    if file_sha256(original) != stereo_marks["secondary_sha256"]:
        raise ValueError("SE scout marks were made for a different source video")
    centers = [
        [clip_indexes[frame], x, y]
        for shot in stereo_marks["shots"] for frame, x, y in shot["secondary_marks"]
        if frame in clip_indexes
    ]
    add_errors(errors, "caltennis_stereo_marks_se_scout", name, video, report, {
        "video_sha256": report["video_sha256"],
        "corrections": visible_labels(video.timestamps_s, centers),
    })

    return {
        "inputs": inputs,
        "gap_groups": {
            group: {"summary": summarize_gaps(windows), "windows": windows} for group, windows in groups.items()
        },
        "error_groups": {
            group: {"summary": summarize_errors(clips), "clips": clips} for group, clips in errors.items()
        },
        "reviewed_wrong_runs": wrong_runs,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
