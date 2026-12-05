"""Measure missing observations in the frozen stride-1 WASB benchmark tracks."""

import json
from itertools import groupby
from pathlib import Path
from statistics import quantiles

from snufspin.tracking import file_sha256, read_ball_track
from snufspin.video import probe_video


PILOT_DIR = Path("outputs/caltennis-pilot")
FLIGHTS = Path("benchmarks/trajectory/pilot-flights.json")
REVIEW = Path("benchmarks/trajectory/pilot-review.json")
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
    percentiles = quantiles(values, n=100, method="inclusive")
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


def audit():
    inputs = {}
    groups = {}
    grid_windows = []
    for name, source in GRIDTRACKNET_VIDEOS.items():
        track = Path("outputs/wasb-comparison-mps") / name / "wasb.json"
        video, _, measured, inputs[name] = load_track(track, Path("outputs") / source)
        grid_windows.append(measure_gaps(name, video.timestamps_s, measured, 0, len(video.timestamps_s) - 1))
    groups["gridtracknet"] = grid_windows

    flight_manifest = read_json(FLIGHTS)
    review = read_json(REVIEW)["flights"]
    for name, clip in flight_manifest.items():
        directory = PILOT_DIR / name
        video, _, measured, inputs[name] = load_track(
            directory / "track.json", directory / "clean.mp4", clip["track_sha256"]
        )
        groups.setdefault(f'caltennis_full_{clip["role"]}', []).append(
            measure_gaps(name, video.timestamps_s, measured, 0, len(video.timestamps_s) - 1)
        )
        windows = groups.setdefault(f'caltennis_flights_{clip["role"]}', [])
        for flight in clip["flights"]:
            bounce = review[flight["id"]]["bounce"]
            if bounce["status"] != "confirmed":
                raise ValueError(f'expected reviewed bounce for {flight["id"]}')
            windows.append(measure_gaps(
                flight["id"], video.timestamps_s, measured, flight["contact_frame"] + 1, bounce["frame"] - 1
            ))

    name = "mar9-se-scout"
    video, _, measured, inputs[name] = load_track(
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

    return {
        "inputs": inputs,
        "gap_groups": {
            group: {"summary": summarize_gaps(windows), "windows": windows} for group, windows in groups.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
