"""Calibrated singles and doubles tracking. Slots persist through missing frames."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from .calibration import Calibration
from .court import COURT_MODEL, DOUBLES_WIDTH, LENGTH
from .pose import Pose
from .tracking import file_sha256
from .video import Video


SIDES = ("near", "far")
SLOTS = {"singles": 1, "doubles": 2}
SCHEMA_VERSION = 2
HIP_HEIGHT_M = .95
AUTO_PAIR_FRACTION = .05
REACQUIRE_S = .75


def tracking_capacity(mode, slot_counts=None):
    if mode in SLOTS and slot_counts is None:
        return dict.fromkeys(SIDES, SLOTS[mode])
    if mode == "auto" and slot_counts is None:
        return dict.fromkeys(SIDES, 2)
    if (mode == "custom" and isinstance(slot_counts, dict) and slot_counts.keys() == set(SIDES)
            and all(type(n) is int and n in (1, 2) for n in slot_counts.values())):
        return dict(slot_counts)
    raise ValueError("use auto, singles, doubles, or specify 1 or 2 slots on each side")


def report_slot_counts(report):
    if report["schema_version"] == 1:
        if report["mode"] not in SLOTS:
            raise ValueError("unsupported legacy player mode")
        return tracking_capacity(report["mode"])
    if report["schema_version"] == SCHEMA_VERSION:
        counts = tracking_capacity("custom", report["slot_counts"])
        if report["mode"] in SLOTS and counts != tracking_capacity(report["mode"]):
            raise ValueError("player mode and slot counts differ")
        if report["mode"] in (*SLOTS, "auto", "custom"):
            return counts
    raise ValueError("unsupported player track")
# Allow recovery beyond a line without admitting the next court.
BASELINE_MARGIN_M = 5.0
SIDELINE_MARGIN_M = 1.5


def side(x):
    return "near" if x < LENGTH / 2 else "far"


def _inside(x, y):
    return (-BASELINE_MARGIN_M <= x <= LENGTH + BASELINE_MARGIN_M
            and -SIDELINE_MARGIN_M <= y <= DOUBLES_WIDTH + SIDELINE_MARGIN_M)


@dataclass(frozen=True)
class Observation:
    pose: Pose
    xy: tuple[float, float]
    position_source: str
    edge_clipped: bool

    @property
    def center(self):
        l, t, r, b = self.pose.box
        return np.array([(l + r) / 2, (t + b) / 2])

    @property
    def height(self):
        return self.pose.box[3] - self.pose.box[1]


def locate(video: Video, calibration: Calibration, pose: Pose) -> Observation | None:
    """Estimate court position from ankles, visible hips or the box bottom."""
    l, t, r, b = pose.box
    if not (0 <= l < r <= video.width and 0 <= t < b <= video.height):
        return None
    margin = max(2, min(video.height, video.width) * .01)
    bottom_cut = b >= video.height - margin
    clipped = bottom_cut or l <= margin or r >= video.width - margin or t <= margin
    ankles = pose.keypoints[15:17]
    reliable = not bottom_cut and all(
        c >= .5 and margin < u < video.width - margin and t <= v < video.height - margin
        for u, v, c in ankles
    )
    camera = calibration.camera
    hips = pose.keypoints[11:13]
    if bottom_cut and camera is not None and all(
        c >= .5 and 0 <= u < video.width and 0 <= v < video.height for u, v, c in hips
    ):
        origin, ray = camera.pixel_ray(np.mean(hips, axis=0)[:2])
        if abs(ray[2]) > 1e-8:
            depth = (HIP_HEIGHT_M - origin[2]) / ray[2]
            if depth > 0:
                x, y = map(float, (origin + depth * ray)[:2])
                return Observation(pose, (x, y), "hips", True) if _inside(x, y) else None

    foot = np.mean(ankles, axis=0)[:2] if reliable else [(l + r) / 2, b]
    try:
        xyz = calibration.mapping.pixel_to_court(foot)
    except ValueError:  # On the horizon.
        return None
    if camera is not None:
        if camera.depth(xyz) <= 0:
            return None
        # A COCO ankle is above the sole. At low camera heights, treating
        # it as paint can move the distant player metres behind the baseline.
        if reliable and camera.center[2] > .09:
            xyz[:2] += (.09 / camera.center[2]) * (camera.center[:2] - xyz[:2])
    x, y = map(float, xyz[:2])
    if not _inside(x, y):
        return None
    return Observation(pose, (x, y), "ankles" if reliable else "box_bottom", clipped)


class _Slot:
    """Short-term image motion is less sensitive to depth jitter than foot XY."""

    def __init__(self, name):
        self.name = name
        self.last = None
        self.time = None
        self.velocity = np.zeros(2)
        self.shirt = None

    def cost(self, obs, time):
        # Unmatched slots cost 1. Prefer continuity over confidence ordering.
        fresh = .85 - .4 * obs.pose.confidence
        if self.last is None:
            return fresh
        dt = time - self.time
        height = max(self.last.height, obs.height)
        expected = self.last.center + self.velocity * min(dt, .25)
        error = np.linalg.norm(expected - obs.center) / height
        color = 0.
        if self.shirt is not None and obs.pose.shirt is not None:
            color = min(.45, math.dist(self.shirt, obs.pose.shirt) * .9)
        if dt > REACQUIRE_S:
            # After a gap, prefer a return at the same edge. Partners may
            # wear similar shirts and reappear on opposite sidelines.
            return fresh - .16 + min(.40, .16 * error / dt) + .6 * color
        if error > .36 + 4.5 * dt:
            return 2.
        scale = abs(math.log(self.last.height / obs.height))
        return .55 * error / (1 + 4 * dt) + .15 * scale + .18 * (1 - obs.pose.confidence) + color

    def update(self, obs, time):
        row = dict(track_id=self.name, visible=obs is not None, edge_clipped=False,
                   x_m=None, y_m=None, position_source=None, box_xyxy_px=None,
                   confidence=None, keypoints=None)
        if obs is None:
            return row
        if self.last is not None and time - self.time < .25:
            dt = time - self.time
            v = (obs.center - self.last.center) / dt
            self.velocity += (1 - math.exp(-dt / .10)) * (v - self.velocity)
        else:
            self.velocity.fill(0.)
        if obs.pose.shirt is not None:
            if self.shirt is None:
                self.shirt = np.array(obs.pose.shirt)
            else:
                # Slow adaptation keeps one crossed frame from changing the template.
                self.shirt += .04 * (np.asarray(obs.pose.shirt) - self.shirt)
        self.last, self.time = obs, time
        row.update(edge_clipped=obs.edge_clipped, x_m=obs.xy[0], y_m=obs.xy[1],
                   position_source=obs.position_source, box_xyxy_px=obs.pose.box,
                   confidence=obs.pose.confidence, keypoints=obs.pose.keypoints)
        return row


def _assign(slots, observations, time):
    costs = [[slot.cost(obs, time) + i * 1e-8 for obs in observations] + [1.] * len(slots)
             for i, slot in enumerate(slots)]
    _, columns = linear_sum_assignment(costs)
    return [slot.update(observations[j] if j < len(observations) else None, time)
            for slot, j in zip(slots, columns)]


def _tracked_frames(candidates, times, counts):
    slots = {s: [_Slot(f"{s}-{i + 1}") for i in range(counts[s])] for s in SIDES}
    return [
        dict(frame=i, **{s: _assign(slots[s], people[s], time) for s in SIDES})
        for i, (time, people) in enumerate(zip(times, candidates, strict=True))
    ]


def with_continuity(times, frames):
    """Mark tracker continuity before slicing contacts, including for old caches."""
    last_seen = {}
    epochs = dict.fromkeys(SIDES, 0)
    result = []
    for time, frame in zip(times, frames, strict=True):
        for side in SIDES:
            slots = frame.get(side, ())
            if not any(p['visible'] for p in slots):
                continue
            # A visible doubles partner anchors the remaining slot. Singles
            # can leave the frame for a full exchange without a partner swap.
            limit = REACQUIRE_S if len(slots) > 1 else 3.5
            if side in last_seen and time - last_seen[side] > limit:
                epochs[side] += 1
            last_seen[side] = time
        result.append(dict(frame, hand_epochs=epochs.copy()))
    return result


def player_report(video, calibration, calibration_sha256, mode, poses, source, *, slot_counts=None):
    counts = tracking_capacity(mode, slot_counts)

    def observed_frames():
        for _, people in zip(video.timestamps_s, poses, strict=True):
            candidates = {s: [] for s in SIDES}
            for pose in people:
                obs = locate(video, calibration, pose)
                if obs is not None:
                    candidates[side(obs.xy[0])].append(obs)
            yield candidates

    observations = observed_frames()
    if mode == "auto":
        observations = list(observations)
    frames = _tracked_frames(observations, video.timestamps_s, counts)
    if mode == "auto":
        # Require distinct simultaneous detections. A brief visitor, or a
        # single player being reacquired in a different slot, cannot add a slot.
        required = max(1, math.ceil(AUTO_PAIR_FRACTION * len(frames)))
        counts = {s: 1 + (sum(all(p["visible"] for p in f[s]) for f in frames) >= required)
                  for s in SIDES}
        if 1 in counts.values():
            frames = _tracked_frames(observations, video.timestamps_s, counts)
    camera = calibration.camera
    return dict(schema_version=SCHEMA_VERSION, court_model=COURT_MODEL,
                video_sha256=file_sha256(video.path),
                calibration_sha256=calibration_sha256, width=video.width, height=video.height,
                frame_count=len(frames), timestamps_s=video.timestamps_s, source=source,
                mode=mode, slot_counts=counts, camera_end=None if camera is None else side(camera.center[0]),
                frames=frames)


def read_players(video: Video, report: dict, calibration_sha256: str):
    """Validate a cached track before joining by presentation frame index."""
    counts = report_slot_counts(report)
    if report["court_model"] != COURT_MODEL or report["camera_end"] not in (*SIDES, None):
        raise ValueError("unsupported player track")
    if report["video_sha256"] != file_sha256(video.path):
        raise ValueError("player track was generated for a different video")
    if report["calibration_sha256"] != calibration_sha256:
        raise ValueError("player track and calibration differ")
    frames = report["frames"]
    if ((report["width"], report["height"]) != (video.width, video.height)
            or len(frames) != report["frame_count"] or len(frames) != len(video.timestamps_s)
            or tuple(report["timestamps_s"]) != video.timestamps_s):
        raise ValueError("player frame metadata does not match the video")
    for i, frame in enumerate(frames):
        if frame["frame"] != i:
            raise ValueError("invalid player frame order")
        for s in SIDES:
            if len(frame[s]) != counts[s]:
                raise ValueError("wrong number of player slots")
            for j, p in enumerate(frame[s]):
                if (p["track_id"] != f"{s}-{j + 1}" or type(p["visible"]) is not bool
                        or type(p["edge_clipped"]) is not bool):
                    raise ValueError("invalid player slot")
                if not p["visible"]:
                    if p["edge_clipped"] or any(p[k] is not None for k in (
                        "x_m", "y_m", "position_source", "confidence", "box_xyxy_px", "keypoints"
                    )):
                        raise ValueError("unexpected pose for missing player")
                    continue
                l, t, r, b = p["box_xyxy_px"]
                joints = np.asarray(p["keypoints"], dtype=float)
                sources = ("ankles", "box_bottom") if report["schema_version"] == 1 else ("ankles", "box_bottom", "hips")
                if (p["position_source"] not in sources
                        or (p["position_source"] == "hips" and not p["edge_clipped"])
                        or not _inside(p["x_m"], p["y_m"]) or side(p["x_m"]) != s
                        or not 0 <= l < r <= video.width or not 0 <= t < b <= video.height
                        or not 0 <= p["confidence"] <= 1 or joints.shape != (17, 3)
                        or not np.isfinite(joints).all() or np.any((joints[:, 2] < 0) | (joints[:, 2] > 1))):
                    raise ValueError(f"invalid player observation at frame {i}")
    return frames
