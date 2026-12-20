"""Offline primary-ball association within a single, already timed shot.

All pixel scales below are for a 1920-wide image. Scores are relative evidence,
not probabilities. The decoder can start late, stop early or return no path.
"""
from dataclasses import dataclass
from math import dist, log1p

import numpy as np

from .court import DOUBLES_WIDTH, LENGTH


@dataclass(frozen=True)
class Peak:
    frame: int
    time: float
    xy: tuple[float, float]
    strength: float
    weak: bool = False
    crop: bool = False


@dataclass(frozen=True)
class Path:
    points: tuple[Peak, ...]
    score: float


def distinct(peaks, scale):
    """Overlapping WASB windows observe the same event. Count it only once."""
    chosen = []
    for p in sorted(peaks, key=lambda p: (p.weak, -p.strength, p.xy)):
        if all(dist(p.xy, q.xy) * scale > 8 for q in chosen):
            chosen.append(p)
            # Bound branching in cluttered frames after spatial suppression.
            if len(chosen) == 6:
                break
    return chosen


def _court_cost(camera, xy, t, duration, target):
    """Soft penalty for rays unable to reach the relevant half of the court.

    X is distance along the court, with the near baseline at zero. Intersect
    the positive ray with a generous 3D corridor including runoff and lobs.
    """
    rays = np.column_stack(((xy - camera['principal_px']) / camera['focal_px'],
                            np.ones(len(t)))) @ camera['world_to_camera']
    origin = np.asarray(camera['position_m'])
    rays = np.where(abs(rays) < 1e-9, 1e-9, rays)
    a = ([-6., -2., -.3] - origin) / rays
    b = ([LENGTH + 6, DOUBLES_WIDTH + 2, 10.] - origin) / rays
    lo = np.maximum(.01, np.minimum(a, b).max(axis=1))
    hi = np.maximum(a, b).min(axis=1)
    cost = 1.5 * (lo > hi)
    if target:
        x = origin[0] + rays[:, 0, None] * np.stack((lo, hi), axis=1)
        progress = x if target == 'far' else LENGTH - x
        # A volley or a short shot need not travel baseline to baseline.
        frac = t / duration
        behind = 14 * frac - progress.max(axis=1)
        ahead = progress.min(axis=1) - (10 + 40 * t)
        cost += np.clip(np.maximum(behind, ahead) / 5, 0, 1.6)
    return cost


def _body_cost(peak, players):
    """Soft evidence only. A real ball may pass a wrist or shoe at contact."""
    if not players:
        return 0.
    frame = players[peak.frame]
    for person in frame['near'] + frame['far']:
        if not person['visible'] or not person.get('keypoints'):
            continue
        _, y1, _, y2 = person['box_xyxy_px']
        for j in (9, 10, 15, 16):
            x, y, confidence = person['keypoints'][j]
            if confidence > .4 and dist(peak.xy, (x, y)) < .07 * (y2 - y1):
                return .85
    return 0.


def _decode(points, reward, scale):
    """Best prefix per (last two peaks, bounce used), with free restarts.

    A triple scores the middle point against both neighbors. In particular,
    the velocity comparison on BOTH ends of a long bridge matters. A wide
    prediction has lower peak likelihood even at zero residual.
    """
    n = len(points)
    t = np.array([p.time for p in points])
    xy = np.array([p.xy for p in points]) * scale
    dt = t[None, :] - t[:, None]
    delta = xy[None, :, :] - xy[:, None, :]
    length = np.linalg.norm(delta, axis=2)
    # Long gaps require another run of evidence to repay the link cost.
    ok = (dt > 0) & (dt <= .9) & (length < 7000 * dt + 6)
    velocity = delta / np.maximum(dt[:, :, None], 1e-8)
    link = 1.25 * np.log1p((dt / .095)**2)
    score = np.full((2, n, n), -np.inf)
    prev = np.full((2, n, n), -1, dtype=int)
    for j in range(n):
        left, right = np.flatnonzero(ok[:, j]), np.flatnonzero(ok[j])
        if not right.size:
            continue
        gain = reward[right] - link[j, right]
        score[0, j, right] = reward[j] + gain
        if not left.size:
            continue
        a, b = dt[left, j, None], dt[j, right]
        vin, vout = velocity[left, j, None], velocity[j, right]
        residual = (vin - vout) * (a*b / (a+b))[:, :, None]
        rate = np.minimum(np.linalg.norm(vin, axis=2), np.linalg.norm(vout, axis=1))
        # Detector noise plus curvature and perspective acceleration.
        sigma = np.hypot(2., .5 * (1000 + 2*rate) * a*b)
        ex, ey = np.moveaxis((residual / sigma[:, :, None])**2, -1, 0)
        cost = .25 * np.log1p(ex + ey)
        # Do not let a large time gap hide a reversal of horizontal travel.
        dx1, dx2 = abs(vin[:, :, 0]*a), abs(vout[:, 0]*b)
        # A large jump should not need a large *per-frame* displacement
        # on the short side as well. Allow a few pixels of localization noise.
        tolerance = np.where(np.maximum(dx1, dx2) > 100, 5., 12.)
        reverse = (vin[:, :, 0] * vout[:, 0] < 0) & (np.minimum(dx1, dx2) > tolerance)
        cost[(ex + ey > 16) | reverse] = np.inf
        bounce = .8 + .25 * np.log1p(ex)
        bounce[(ex > 16) | reverse | (vin[:, :, 1] <= 0) | (vout[:, 1] >= 0)] = np.inf

        def extend(old, new, penalty):
            values = score[old, left, j, None] + gain - penalty
            ix = values.argmax(axis=0)
            best = values[ix, np.arange(len(right))]
            mask = best > score[new, j, right]
            score[new, j, right[mask]] = best[mask]
            prev[new, j, right[mask]] = old*n + left[ix[mask]]

        extend(0, 0, cost)
        extend(1, 1, cost)
        extend(0, 1, bounce)

    # Backtrack distinct endings. Suppress near-copies of the same branch.
    paths = []
    for end in np.argsort(score.max(axis=(0, 1)))[::-1]:
        state, j = divmod(int(score[:, :, end].argmax()), n)
        total = score[state, j, end]
        if total < 4:
            break
        ids = [int(end), j]
        while (code := prev[state, ids[-1], ids[-2]]) >= 0:
            state, j = divmod(int(code), n)
            ids.append(j)
        ids.reverse()
        if sum(not points[i].weak for i in ids) < 4 or t[ids[-1]] - t[ids[0]] < .09:
            continue
        if np.linalg.norm(np.ptp(xy[ids], axis=0)) < 20:
            continue
        if any(len(set(ids) & seen) > .6 * min(len(ids), len(seen)) for seen, _ in paths):
            continue
        paths.append((set(ids), Path(tuple(points[i] for i in ids), float(total))))
        if len(paths) == 3:
            break
    return [path for _, path in paths]


def trajectories(frames, camera, duration, target=None, players=None):
    """Return competing measured paths in descending order, before abstention."""
    if target not in (None, 'near', 'far') or not np.isfinite(duration) or duration <= 0:
        raise ValueError('invalid shot duration or target')
    scale = 1920 / camera['image_size_px'][0]
    points = [p for frame in frames for p in distinct(frame, scale)]
    if len(points) < 4:
        return []
    points.sort(key=lambda p: p.time)
    xy = np.asarray([p.xy for p in points])
    t = np.asarray([p.time for p in points])
    cost = _court_cost(camera, xy, t, duration, target)
    # Count other spatially distinct peaks in a short local time window.
    # Competing runs should not become stronger by overlapping more windows.
    reward = []
    for i, p in enumerate(points):
        nearby = (abs(t - p.time) < .10) & (np.linalg.norm(xy - xy[i], axis=1)*scale < 150)
        clutter = nearby.sum() - len(set(t[nearby]))
        evidence = .15 + .65*p.strength if p.weak else .85 + .1*log1p(p.strength)
        reward.append(evidence - .18*log1p(clutter) - cost[i] - _body_cost(p, players))
    return _decode(points, np.array(reward), scale)
