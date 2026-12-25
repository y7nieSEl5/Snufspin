"""Fixed-camera court selection and refinement from source-resolution paint."""

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import CourtMapping
from .court import LANDMARKS, LINES
from .court_review import markings_agree

_SEGMENTS = {line: np.array([LANDMARKS[n][:2] for n in ends]) for line, ends in LINES.items()}
_ALONG = {name for name in LINES if "baseline" not in name and not name.startswith("service")}


@dataclass
class PaintCandidate:
    mapping: CourtMapping
    score: float
    frames: dict


def _sample_segment(points, width, height, step=2):
    """Clip a projected segment to the image, then sample at fixed pixel spacing."""
    start, end = points
    vector = end - start
    length = np.linalg.norm(vector)
    if length < 1e-6:
        return np.empty((0, 2)), np.zeros(2), 0.0
    first, last = 0.0, 1.0
    for origin, delta, bound in zip(start, vector, (width - 1, height - 1)):
        if abs(delta) < 1e-8:
            if not 0 <= origin <= bound:
                return np.empty((0, 2)), np.zeros(2), 0.0
            continue
        a, b = sorted((-origin / delta, (bound - origin) / delta))
        first, last = max(first, a), min(last, b)
    visible = max(0.0, last - first) * length
    count = int(np.ceil(visible / step))
    t = first + (np.arange(count) + 0.5) / max(count, 1) * (last - first)
    return start + t[:, None] * vector, vector[::-1] * [-1, 1] / length, visible


def _ridge_strength(gray, samples, normal, radius):
    # Search offsets around each projected point, comparing the center with both flanks.
    offsets = np.arange(-radius - 10, radius + 11)
    coords = samples[:, None, :] + offsets[None, :, None] * normal
    columns, rows = np.moveaxis(coords.astype(np.float32), -1, 0)
    values = cv2.remap(gray, columns, rows, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float)
    center = (values[:, 9:-11] + 2 * values[:, 10:-10] + values[:, 11:-9]) / 4
    strength = np.maximum.reduce([
        center - np.maximum(values[:, 10 - flank:-10 - flank],
                            values[:, 10 + flank:values.shape[1] - 10 + flank])
        for flank in (3, 6, 10)
    ])
    return strength


def ridge_offsets(gray, points, normal, radius, *, center_bias=0.):
    """Interpolate the peak within the search band, sampling one extra pixel on each side."""
    values = _ridge_strength(gray, points, normal, radius + 1)
    scores = values[:, 1:-1]
    if center_bias:
        scores = scores - abs(np.arange(-radius, radius + 1)) * center_bias
    peaks = 1 + scores.argmax(axis=1)
    left, center, right = values[np.arange(len(points))[:, None], peaks[:, None] + [-1, 0, 1]].T
    delta = .5 * (right - left) / np.maximum(2 * center - left - right, 1e-6)
    offset = peaks - radius - 1 + delta.clip(-.5, .5)
    return offset, center >= 12, (center >= left) & (center >= right)


def score_mapping(mapping, gray_frames):
    """Rank by visible support and subpixel centering, keeping binary votes for eligibility."""
    height, width = next(iter(gray_frames.values())).shape
    radius = max(1, round(width / 960))
    lines = {}
    for name, xy in _SEGMENTS.items():
        lines[name] = _sample_segment(mapping.project(xy), width, height)
    samples = max(1, sum(len(points) for points, _, _ in lines.values()))
    scores = {}
    for index, gray in gray_frames.items():
        measurements = {}
        for name, (points, normal, visible) in lines.items():
            hits, quality = 0, 0.
            if len(points):
                offset, hit, _ = ridge_offsets(gray, points, normal, radius)
                hits = int(hit.sum())
                quality = float(np.sum(1 / (1 + (offset[hit] / radius) ** 2)))
            measurements[name] = {
                "visible_px": float(visible), "samples": len(points), "paint_hits": hits, "aligned_hits": quality,
                "support": hits / len(points) if len(points) else None,
            }
        supported = {name: line["support"] for name, line in measurements.items() if line["samples"] >= 12}
        along = sum(measurements[name]["visible_px"] for name in supported.keys() & _ALONG
                    if supported[name] >= 0.5)
        across = sum(measurements[name]["visible_px"] for name in supported.keys() - _ALONG
                     if supported[name] >= 0.5)
        scores[index] = {
            "markings": measurements,
            "score": (sum(line["aligned_hits"] - .5 * (line["samples"] - line["paint_hits"])
                          for line in measurements.values()) / samples),
            "supported": markings_agree(supported) and min(along, across) >= width * 0.18,
        }
    return PaintCandidate(mapping, sum(frame["score"] for frame in scores.values()), scores)


def bidirectional_paint(frame, *, both_baselines=False):
    """Require two individually supported markings per direction plus visible coverage."""
    strong = {name for name, row in frame["markings"].items()
              if row["samples"] >= 12 and row["support"] >= .5}
    if both_baselines and not {"baseline_a", "baseline_b"} <= strong:
        return False
    return frame["supported"] and min(len(strong & _ALONG), len(strong - _ALONG)) >= 2
