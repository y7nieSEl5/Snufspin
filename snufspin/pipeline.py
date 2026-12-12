from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import dist, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable

from .tracking import BallPoint, index_ball_points
from .video import Video


@dataclass(frozen=True)
class ShotLabels:
    stroke: str | None = None
    intent: str | None = None
    spin: tuple[str, ...] | None = None
    source: str = "manual"


@dataclass(frozen=True)
class MetricPoint:
    frame: int
    x_m: float
    y_m: float
    z_m: float


@dataclass(frozen=True)
class MetricTrack:
    method: str
    samples: tuple[MetricPoint, ...]


@dataclass(frozen=True)
class Shot:
    contact_frame: int
    end_frame: int
    end_event: str | None = None
    labels: ShotLabels | None = None
    metric_track: MetricTrack | None = None


@dataclass(frozen=True)
class ShotInput:
    video: Video
    shot: Shot
    ball_track: tuple[BallPoint, ...]
    player_frames: tuple[dict, ...] = ()


Classifier = Callable[[ShotInput], ShotLabels | None]
Reconstructor = Callable[[ShotInput], MetricTrack | None]


def supplied_labels(inputs: ShotInput) -> ShotLabels | None:
    return inputs.shot.labels


def supplied_metric_track(inputs: ShotInput) -> MetricTrack | None:
    return inputs.shot.metric_track


def summarize_speed(video: Video, shot: Shot, track: MetricTrack | None) -> dict:
    if track is None or not track.samples:
        return {"status": "unavailable", "reason": "missing_metric_trajectory"}

    frames = [point.frame for point in track.samples]
    times = [video.time_at(frame) for frame in frames]
    if any(a >= b for a, b in zip(frames, frames[1:])):
        raise ValueError("metric trajectory frames must be unique and increasing")
    if frames[0] < shot.contact_frame or frames[-1] > shot.end_frame:
        raise ValueError("metric trajectory samples must lie within the shot")

    coordinates = [(point.x_m, point.y_m, point.z_m) for point in track.samples]
    if not all(isfinite(axis) for point in coordinates for axis in point):
        raise ValueError("metric trajectory coordinates must be finite")
    if len(times) < 2:
        return {"status": "unavailable", "reason": "insufficient_metric_samples"}
    distance_m = sum(dist(a, b) for a, b in zip(coordinates, coordinates[1:]))
    average_speed_kmh = 3.6 * distance_m / (times[-1] - times[0])
    if not isfinite(average_speed_kmh):
        raise ValueError("metric trajectory produced a non-finite speed")

    return {
        "status": "available",
        "method": track.method,
        "average_speed_kmh": average_speed_kmh,
        "start_s": times[0],
        "end_s": times[-1],
        "samples": len(times),
        "covers_shot": frames[0] == shot.contact_frame and frames[-1] == shot.end_frame,
    }


def load_or_track_players(
    video: Video, calibration_path: Path, *, cache: Path | None = None,
    mode: str = "auto", slot_counts: dict | None = None,
    weights: Path = Path("data/players/yolo11m-pose.pt"), device: str = "cpu",
    image_size: int = 1920, batch_size: int = 1,
) -> dict:
    """Reuse a matching player sidecar before loading the pose model."""
    from .calibration import read_calibration
    from .players import SCHEMA_VERSION, player_report, read_players, tracking_capacity
    from .pose import WEIGHTS_SHA256, PoseDetector

    data = calibration_path.read_bytes()
    digest = sha256(data).hexdigest()
    calibration = read_calibration(video, json.loads(data))
    capacity = tracking_capacity(mode, slot_counts)
    config = dict(mode=mode, capacity=capacity, weights_sha256=WEIGHTS_SHA256,
                  device=device, image_size=image_size, batch_size=batch_size)
    if cache is not None:
        if cache.resolve() in (video.path.resolve(), calibration_path.resolve()):
            raise ValueError("player cache path must differ from the video and calibration paths")
        try:
            report = json.loads(cache.read_bytes())
            if report["schema_version"] == SCHEMA_VERSION and report.get("tracking_config") == config:
                read_players(video, report, digest)
                return report
        except (FileNotFoundError, ValueError, KeyError, TypeError, AttributeError):
            pass  # Missing, incompatible or malformed cache. Generate a fresh sidecar.

    detector = PoseDetector(weights, device, image_size, batch_size)
    report = player_report(video, calibration, digest, mode,
                           detector.frames(video, calibration.camera), detector.source,
                           slot_counts=slot_counts)
    report["tracking_config"] = config
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache.parent, delete=False) as temp:
            temp_path = Path(temp.name)
            try:
                json.dump(report, temp, separators=(",", ":"), allow_nan=False)
                temp.close()
                temp_path.replace(cache)
            finally:
                temp_path.unlink(missing_ok=True)
    return report


def analyze(
    video: Video,
    ball_track: tuple[BallPoint, ...],
    shots: tuple[Shot, ...],
    *,
    player_frames: tuple[dict, ...] = (),
    classify: Classifier = supplied_labels,
    reconstruct: Reconstructor = supplied_metric_track,
) -> list[dict]:
    points_by_frame = index_ball_points(video, ball_track)

    if player_frames and (len(player_frames) != len(video.timestamps_s)
                          or any(row["frame"] != i for i, row in enumerate(player_frames))):
        raise ValueError("player frames must match the video frame order")

    results = []
    previous_end = -1
    for shot in shots:
        contact_s = video.time_at(shot.contact_frame)
        end_s = video.time_at(shot.end_frame)
        if shot.contact_frame < previous_end or shot.end_frame <= shot.contact_frame:
            raise ValueError("shots must be ordered and may only overlap at a shared endpoint")
        previous_end = shot.end_frame
        points = tuple(
            points_by_frame[frame]
            for frame in range(shot.contact_frame, shot.end_frame + 1)
            if frame in points_by_frame
        )
        inputs = ShotInput(video, shot, points, player_frames[shot.contact_frame:shot.end_frame + 1])
        labels = classify(inputs)
        results.append({
            "contact_frame": shot.contact_frame,
            "contact_s": contact_s,
            "end_frame": shot.end_frame,
            "end_s": end_s,
            "end_event": shot.end_event,
            "tracked_frames": len(points),
            "labels": asdict(labels) if labels is not None else None,
            "speed": summarize_speed(video, shot, reconstruct(inputs)),
        })
    return results
