"""Local image-space evidence for a measured rebound track."""

from itertools import combinations

import numpy as np


def coherent_run(frames, elapsed, pixels, width, *, min_points=4, min_span_s=.045,
                 latest_start_s=.075):
    """Return detection indices using the pilot WASB line and continuity gate."""
    if len(frames) < min_points:
        return np.empty(0, dtype=int)
    cutoff = max(2., width / 480)
    best, best_score = np.empty(0, dtype=int), (-1, -np.inf)
    for first, last in combinations(range(len(frames)), 2):
        slope = (pixels[last] - pixels[first]) / (elapsed[last] - elapsed[first])
        predicted = pixels[first] + (elapsed - elapsed[first])[:, None] * slope
        errors = np.linalg.norm(pixels - predicted, axis=1)
        valid = np.flatnonzero(errors <= cutoff)
        groups = np.split(valid, np.flatnonzero(np.diff(frames[valid]) > 2) + 1)
        for group in groups:
            if len(group) < min_points:
                continue
            left, right = group[0], group[-1]
            if elapsed[left] > latest_start_s or elapsed[right] - elapsed[left] < min_span_s:
                continue
            if np.linalg.norm(predicted[right] - predicted[left]) < cutoff:
                continue
            score = (len(group), -float(np.sum(errors[group] ** 2)))
            if score > best_score:
                best, best_score = group, score
    return best
