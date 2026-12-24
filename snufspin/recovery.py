"""Offline recovery from subthreshold WASB measurements."""
import math

import numpy as np


def weak_peaks(heatmap, affine):
    """Local maxima in one stride-one window, mapped back to source pixels."""
    import cv2

    if heatmap.max() < 0.1:
        return []
    local = cv2.dilate(heatmap, np.ones((5, 5), np.uint8))
    y, x = np.nonzero((heatmap >= 0.1) & (heatmap <= 0.5) & (heatmap == local))
    return [(*map(float, affine @ [a, b, 1]), float(heatmap[b, a])) for a, b in zip(x, y)]


def _joined(times, xy, knots, query):
    """Fit two quadratics meeting at an unknown time, robust to stray anchors."""
    def design(t):
        delta = t - knots[:, None]
        left, right = np.minimum(delta, 0), np.maximum(delta, 0)
        return np.stack((np.ones_like(delta), left, right, left**2, right**2), axis=-1)

    a = design(times)
    ridge = np.diag([1e-10, 1e-8, 1e-8, 4e-6, 4e-6])
    weights = np.ones(a.shape[:2])
    for _ in range(3):
        at = a.swapaxes(1, 2) * weights[:, None, :]
        params = np.linalg.solve(at @ a + ridge, at @ xy)
        errors = np.sum((a @ params - xy)**2, axis=-1)
        weights = 1 / (1 + errors / 36)
    cost = np.log1p(errors / 16).sum(1) + np.sum(params[:, 3:]**2, axis=(1, 2)) / 4000**2
    return (design(query) @ params)[cost.argmin()]


def _guides(times, path, left, right, frames):
    a, b = left[-1], right[0]
    start, end = times[a], times[b]
    duration = end - start
    query = np.array([times[i] for i in frames])
    u = (query - start) / duration
    p, q = np.array(path[a]), np.array(path[b])
    yield p + u[:, None] * (q - p)
    if min(len(left), len(right)) < 2:
        return

    def velocity(ids):
        t = np.array([times[i] for i in ids])
        return np.polyfit(t - t[0], [path[i] for i in ids], 1)[0]

    v, w = velocity(left[-4:]), velocity(right[:4])
    s = u[:, None]
    blend = s*s*(3 - 2*s)
    yield (1 - blend)*p + blend*q + duration*s*(1 - s)*((1 - s)*v - s*w)

    if min(len(left), len(right)) >= 3:
        ids = left[-6:] + right[:6]
        t = (np.array([times[i] for i in ids]) - start) / duration
        xy = np.array([path[i] for i in ids])

        def fit(knot):
            def design(x):
                cols = [np.ones_like(x), x, x*x]
                if knot is not None:
                    cols.append(np.maximum(0, x - knot))
                return np.column_stack(cols)

            matrix = design(t)
            coeff = np.linalg.lstsq(matrix, xy, rcond=None)[0]
            return np.square(xy - matrix @ coeff).sum(), design(u) @ coeff

        error, quad = fit(None)
        yield quad
        loss, broken = min((fit(k) for k in np.linspace(0, 1, 11)), key=lambda pair: pair[0])
        if loss + 36 < .75 * error:
            yield broken

    ids = [i for i in left + right if start - .43 <= times[i] <= end + .43]
    if len(ids) >= 7 and ids[1] <= a and ids[-2] >= b:
        yield _joined(np.array([times[i] for i in ids]), np.array([path[i] for i in ids]),
                      np.linspace(start, end, 41), query)


def _decode(frames, guide, peaks):
    """Maximize peak support along a guide. Skipping resets residual motion."""
    states = [(None, 0., {})]
    for i, center in zip(frames, guide, strict=True):
        _, best, prefix = max(states, key=lambda state: state[1])
        new = [(None, best, prefix)]
        for x, y, strength in peaks[i]:
            delta = x - center[0], y - center[1]
            radius = math.hypot(*delta)
            if radius > 24:
                continue

            def transition(state):
                prev, score, _ = state
                if prev is None:
                    return score - .85
                change = math.dist(prev, delta)
                return score + .45 - min(2., .5 * math.log1p((change / 4)**2))

            old = max(states, key=transition)
            score = transition(old) + 1.4 + math.log(strength / .10) - .5 * (radius / 9)**2
            new.append((delta, score, old[2] | {i: (x, y, strength)}))
        states = new
    _, score, selected = max(states, key=lambda state: state[1])
    return score, selected


def recover(track, peaks, min_peak=0.1):
    """Add only measured maxima inside short bracketed gaps. Keep anchors frozen."""
    if not .1 <= min_peak <= .5:
        raise ValueError("recovery peak threshold must be in [0.1, 0.5]")
    times = track["timestamps_s"]
    if len(peaks) != len(times):
        raise ValueError("peak count differs from video frame count")
    path = {p["frame"]: (p["x_px"], p["y_px"]) for p in track["ball_track"]}
    ids = sorted(path)
    additions = {}
    for j, (a, b) in enumerate(zip(ids, ids[1:])):
        if b == a + 1 or times[b] - times[a] > .4:
            continue
        frames = range(a + 1, b)
        candidates = {}
        for i in frames:
            kept = []
            for x, y, score in sorted(peaks[i], key=lambda p: -p[2]):
                if not (min_peak <= score <= .5 and 0 <= x < track["width"] and 0 <= y < track["height"]):
                    continue
                if all(math.hypot(x - u, y - v) >= 4 for u, v, _ in kept):
                    kept.append((x, y, score))
            candidates[i] = kept
        if not any(candidates.values()):
            continue
        left = [i for i in ids[max(0, j-13):j+1] if times[i] >= times[a] - .45]
        right = [i for i in ids[j+1:j+15] if times[i] <= times[b] + .45]
        trials = (_decode(frames, g, candidates) for g in _guides(times, path, left, right, frames))
        _, chosen = max(trials, key=lambda pair: pair[0])
        additions.update(chosen)

    points = list(track["ball_track"])
    for i, (x, y, strength) in additions.items():
        points.append(dict(frame=i, x_px=x, y_px=y, confidence=strength, provenance="measured"))
    info = dict(method="weak-peaks-2d", min_peak=min_peak, frames=sorted(additions))
    return dict(track, source=dict(track["source"], recovery=info),
                ball_track=sorted(points, key=lambda p: p["frame"]))
