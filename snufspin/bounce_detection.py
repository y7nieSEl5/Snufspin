"""Find the first supported court bounce after a known hit in a fixed-camera track."""

from dataclasses import dataclass

import numpy as np

from .flight import fit_flight
from .outgoing import coherent_run


@dataclass(frozen=True)
class Bounce:
    time_s: float
    sigma_s: float
    score: float


def _fit(design, pixels, noise):
    """Huber reweighting limits the influence of a single displaced center."""
    weights = np.ones(len(pixels))
    for _ in range(3):
        root = np.sqrt(weights[:, None])
        coef = np.linalg.lstsq(design * root, pixels * root, rcond=None)[0]
        errors = np.linalg.norm(design @ coef - pixels, axis=1)
        weights = np.minimum(1., noise / np.maximum(errors, 1e-8))
    loss = np.where(errors <= noise, errors**2 / 2, noise * (errors - noise / 2))
    return coef, errors, loss.sum()


def detect(frames, times, pixels, camera, width, cadence):
    """Search a single fixed-camera shot on its measured, undistorted pixel track.

    The smooth null is quadratic. The alternative adds one continuous hinge
    with an independent velocity jump in each pixel coordinate. The score is
    the mean reduction in robust loss in units of squared localization noise.
    """
    noise = max(1., width / 640.)
    candidates = []
    for i in range(4, len(times) - 3):
        left, right = times[i - 1:i + 1]
        if right - left > min(.075, 3.1 * cadence):
            continue
        mid = (left + right) / 2
        lo, hi = np.searchsorted(times, [mid - .16, mid + .15])
        local = times[lo:hi]
        npre = i - lo
        if npre < 4 or len(local) - npre < 4:
            continue
        if left - local[0] < .055 or local[-1] - right < .045:
            continue
        xy = pixels[lo:hi]
        t = local - mid
        base = np.column_stack((np.ones(len(t)), t, t*t))
        _, _, smooth = _fit(base, xy, noise)
        best = None
        for event in (left, mid, right):
            design = np.column_stack((base, np.maximum(0., local - event)))
            coef, errors, cost = _fit(design, xy, noise)
            # The normal component of a court impulse points up in the world.
            # Project that direction into undistorted pixel coordinates at impact.
            k = camera.intrinsics.K
            up = k[:2, :2] @ camera.R[:2, 2] + (k[:2, 2] - xy[npre]) * camera.R[2, 2]
            dv = coef[-1]
            if dv @ up <= .35 * np.linalg.norm(dv) * np.linalg.norm(up):
                continue
            if np.linalg.norm(dv) * .05 < 3 * noise:
                continue
            clean = errors <= 2 * noise
            if (clean[:npre].sum() < max(4, .75 * npre)
                    or clean[npre:].sum() < max(4, .75 * (len(local) - npre))):
                continue
            gain = (smooth - cost) / (len(local) * noise**2)
            if gain < .45 or cost > .55 * smooth:
                continue
            if best is None or gain > best.score:
                best = Bounce(float(event), float(max(cadence / 2, (right - left) / 2)), float(gain))
        if best is None:
            continue
        # Check the actual measurements strictly after the proposed impact.
        j = np.searchsorted(times, best.time_s, side="right")
        stop = np.searchsorted(times, best.time_s + .15, side="right")
        run = coherent_run(frames[j:stop], times[j:stop] - best.time_s, pixels[j:stop], width)
        if len(run) and times[j + run[0]] - best.time_s <= 2.1 * cadence:
            candidates.append(best)
    if not candidates:
        return None
    # Neighbouring splits describe the same kink; later bounces are separate.
    first_cluster = [c for c in candidates if c.time_s <= candidates[0].time_s + .065]
    return max(first_cluster, key=lambda c: c.score)


def incoming_prefix(frames, times, pixels, width):
    """Stop at lost continuity or a change in motion, reserving the last two points.

    Two terminal centers can belong to a poorly tracked rebound. They cannot
    establish an outgoing arc on their own.
    """
    if not len(frames):
        return 0
    noise = max(1., width / 640.)
    for i in range(1, len(frames)):
        if times[i] - times[i - 1] > .08:
            return max(0, i - 2)
        lo = np.searchsorted(times[:i], times[i] - .20)
        if i - lo < 4:
            continue
        t = times[lo:i] - times[i]
        design = np.column_stack((np.ones(len(t)), t, t*t))
        coef, _, _ = _fit(design, pixels[lo:i], noise)
        if np.linalg.norm(coef[0] - pixels[i]) > 4 * noise:
            return max(0, i - 2)
    return max(0, len(frames) - 2)


def predict_landing(video, camera, points, hit_frame):
    """Short gravity extrapolation, checked against a fit with its tail withheld."""
    if len(points) < 8:
        return None
    end_s = video.time_at(points[-1].frame)
    predictions = []
    for subset in (points, points[:-2]):
        fit = fit_flight(video, camera, subset, subset[0].frame, subset[-1].frame)
        if fit.track is None:
            return None
        diag = fit.diagnostics
        if diag["inlier_frames"][-1] != subset[-1].frame:
            return None
        t0 = video.time_at(diag["inlier_frames"][0])
        p = np.array(diag["position_at_first_sample_m"])
        v = np.array(diag["velocity_at_first_sample_m_s"])
        g = -diag["gravity_m_s2"][2]
        discriminant = v[2]**2 + 2*g*(p[2] - .033)
        if discriminant <= 0 or v[2] - g*(end_s - t0) >= 0:
            return None
        dt = (v[2] + np.sqrt(discriminant)) / g
        event = t0 + dt
        xy = p[:2] + dt * v[:2]
        if not end_s <= event <= end_s + .20 or camera.depth(np.r_[xy, .033]) <= 0:
            return None
        predictions.append((event, xy))
    (time, xy), (other, other_xy) = predictions
    if abs(time - other) > .035 or np.linalg.norm(xy - other_xy) > .5:
        return None
    return {"time_s": float(time - video.time_at(hit_frame)), "xy_m": xy.tolist(),
            "method": "incoming_gravity_extrapolation"}
