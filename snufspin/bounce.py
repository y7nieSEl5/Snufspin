"""Single-camera evidence and reconstruction around a marked first bounce."""

from bisect import bisect_left
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .tracking import BallPoint, index_ball_points
from .video import Video

_POST_WINDOW_S = 0.15
_MIN_OUTGOING_POINTS = 4
_MIN_OUTGOING_SPAN_S = 0.045


@dataclass(frozen=True)
class OutgoingEvidence:
    last_frame: int
    observed: tuple[BallPoint, ...]
    usable: tuple[BallPoint, ...]


def outgoing_evidence(video: Video, points: tuple[BallPoint, ...], bounce_frame: int) -> OutgoingEvidence:
    """Select a short coherent outgoing run from measured or manual source pixels."""
    after = video.time_at(bounce_frame) + _POST_WINDOW_S
    times = video.timestamps_s
    edge = bisect_left(times, after, lo=bounce_frame)
    nearest = min((max(bounce_frame, edge - 1), min(len(times) - 1, edge)), key=lambda i: abs(times[i] - after))
    by_frame = index_ball_points(video, points)
    observed = tuple(by_frame[i] for i in range(bounce_frame + 1, nearest + 1)
                     if i in by_frame and by_frame[i].provenance in {"measured", "manual"})
    if len(observed) < _MIN_OUTGOING_POINTS:
        return OutgoingEvidence(nearest, observed, ())

    t = np.array([times[p.frame] - times[bounce_frame] for p in observed])
    xy = np.array([(p.x_px, p.y_px) for p in observed])
    cutoff_px = max(2.0, video.width / 480)
    best, best_score = (), (-1, -np.inf)
    for first, last in combinations(range(len(observed)), 2):
        slope = (xy[last] - xy[first]) / (t[last] - t[first])
        predicted = xy[first] + (t - t[first])[:, None] * slope
        errors = np.linalg.norm(xy - predicted, axis=1)
        # A local linear image model is a gate on tracker jumps before 3D fitting.
        valid = np.flatnonzero(errors <= cutoff_px)
        frames = np.array([observed[i].frame for i in valid])
        groups = np.split(valid, np.flatnonzero(np.diff(frames) > 2) + 1)
        for group in groups:
            if len(group) < _MIN_OUTGOING_POINTS:
                continue
            left, right = group[0], group[-1]
            span = t[right] - t[left]
            if t[left] > _POST_WINDOW_S / 2 or span < _MIN_OUTGOING_SPAN_S:
                continue
            if np.linalg.norm(predicted[right] - predicted[left]) < cutoff_px:
                continue
            score = (len(group), -float(np.sum(errors[group] ** 2)))
            if score > best_score:
                best, best_score = tuple(observed[i] for i in group), score
    return OutgoingEvidence(nearest, observed, best)
