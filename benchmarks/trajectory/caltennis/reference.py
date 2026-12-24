"""Build stereo bounce references without using neural predictions or the ODE."""

import numpy as np
from scipy.optimize import least_squares

from .alignment import interpolate
from .geometry import triangulate
from ..two_arc.ode_benchmark import BALL_RADIUS, G


def matched(cameras, west, east):
    other = interpolate(east, west[:, 0])
    xyz, angle, error = triangulate(cameras, west[:, 1:], other)
    x, y, z = xyz.T
    keep = ((angle >= 27) & (error <= 5) & (abs(x - 11.885) < 18)
            & (abs(y - 5.485) < 8) & (z >= -0.12) & (z < 8))
    return np.column_stack((west[:, 0], xyz, angle, error, west[:, 1:], other))[keep]


def contact(points, guess):
    """Free-height local change point with separate pre/post velocities and curvatures."""
    local = points[abs(points[:, 0] - guess[0]) < 0.24]
    t, xyz = local[:, 0], local[:, 1:4]
    near = np.linalg.norm(xyz - guess[1:4], axis=1) < 0.25 + 40 * abs(t - guess[0])
    t, xyz = t[near], xyz[near]
    before, after = t < guess[0], t > guess[0]
    if min(before.sum(), after.sum()) < 4:
        return None
    initial = np.r_[guess[0], guess[1:4],
                    np.polyfit(t[before] - guess[0], xyz[before], 1)[0],
                    np.polyfit(t[after] - guess[0], xyz[after], 1)[0], G, G]

    def residual(params):
        dt = (t - params[0])[:, None]
        velocity = np.where(dt < 0, params[4:7], params[7:10])
        acceleration = np.where(dt < 0, params[10:13], params[13:16])
        predicted = params[1:4] + dt * velocity + 0.5 * dt**2 * acceleration
        # A weak curvature constraint stabilizes short intervals near the turn.
        return np.r_[(predicted - xyz).ravel(), 0.009 * (params[10:] - np.tile(G, 2))]

    fit = least_squares(residual, initial, loss="soft_l1", f_scale=0.035, max_nfev=50)
    time, x, y, z = fit.x[:4]
    vin, vout = fit.x[4:7], fit.x[7:10]
    if (not fit.success or abs(time - guess[0]) > 0.095 or abs(z - BALL_RADIUS) > 0.075
            or not (-2 < x < 26 and -1 < y < 12) or abs(x - 11.885) < 1.0
            or not (-20 < vin[2] < -1.5 and 0.8 < vout[2] < 15)
            or not 5 < abs(vin[0]) < 45 or vin[0] * (x - 11.885) <= 0
            or not 0.25 < vout[0] / vin[0] < 1.15):
        return None
    good = np.linalg.norm(fit.fun[:-6].reshape(-1, 3), axis=1) <= 0.115
    for direction in (-1, 1):
        offsets = (t[good] - time) * direction
        support = offsets[offsets > 0]
        if len(support) < 4 or support.min() > 0.075 or support.max() < 0.090:
            return None
    return fit.x


def extend(points, params, incoming):
    """Follow each arc to its last coherent measurement, stopping at a gap or reversal."""
    time, center = params[0], params[1:4]
    velocity = params[4:7] if incoming else params[7:10]
    acceleration = params[10:13] if incoming else params[13:16]
    elapsed = points[:, 0] - time
    distance = -elapsed if incoming else elapsed
    order = np.flatnonzero((distance > 0) & (distance < (1.6 if incoming else 0.6)))
    selected = []
    previous = 0.
    for i in order[::-1] if incoming else order:
        if distance[i] - previous > 0.14:
            break
        dt = elapsed[i]
        predicted = center + dt * velocity + 0.5 * dt**2 * acceleration
        if np.linalg.norm(predicted - points[i, 1:4]) > 0.16:
            continue
        selected.append(i)
        previous = distance[i]
        if len(selected) >= 5 and previous > 0.12:
            u = elapsed[selected]
            design = np.column_stack((u, 0.5 * u**2))
            velocity, acceleration = np.linalg.lstsq(
                np.vstack([design, [0, 0.007]]),
                np.vstack([points[selected, 1:4] - center, 0.007 * G]), rcond=None)[0]
    return points[sorted(selected)]


def segments(points):
    # Multiple low samples at the same turn are a single candidate.
    low = points[points[:, 3] < 0.45]
    for group in np.split(low, np.flatnonzero(np.diff(low[:, 0]) > 0.22) + 1):
        if not len(group):
            continue
        params = contact(points, group[group[:, 3].argmin()])
        if params is None:
            continue
        pre, post = (extend(points, params, side) for side in (True, False))
        if len(pre) < 8 or len(post) < 4:
            continue
        if np.ptp(pre[:, 0]) < 0.25 or np.ptp(post[:, 0]) < 0.075:
            continue
        if abs(pre[-1, 1] - pre[0, 1]) < 4 or np.ptp(pre[:, 3]) < 0.55:
            continue
        yield params, pre, post


def airborne(points, bounces):
    """Find coherent cross-net flights even when a bounce has no stereo support."""
    x = points[:, 1] - 11.885
    crossing = np.flatnonzero((x[:-1] * x[1:] <= 0) & (np.diff(points[:, 0]) < 0.08))
    last = -np.inf
    for i in crossing:
        t = points[i, 0]
        if t < last or not (0.89 < points[i, 3] < 6.0 and 0 <= points[i, 2] <= 10.97):
            continue
        near = points[abs(points[:, 0] - t) < 0.13]
        if len(near) < 6:
            continue
        dt = near[:, 0] - t
        velocity, center = np.polyfit(dt, near[:, 1:4] - 0.5 * dt[:, None]**2 * G, 1)
        if not 6 < abs(velocity[0]) < 50:
            continue
        if any(0 < params[0] - t < 1.6 and params[4] * velocity[0] > 0
               for params, _, _ in bounces):
            continue
        seed = np.r_[t, center, velocity, velocity, G, G]
        arc = np.vstack((extend(points, seed, True), points[i], extend(points, seed, False)))
        if len(arc) < 14 or np.ptp(arc[:, 0]) < 0.4 or np.ptp(arc[:, 1]) < 7:
            continue
        if arc[:, 3].min() < 0.18:
            continue
        elapsed = arc[:, 0] - t
        fit = np.polynomial.polynomial.polyfit(elapsed, arc[:, 1:4], 2)
        error = np.linalg.norm(np.polynomial.polynomial.polyval(elapsed, fit).T - arc[:, 1:4], axis=1)
        if np.sqrt(np.mean(error**2)) > 0.09 or not -16 < fit[2, 2] < -0.5:
            continue
        last = arc[-1, 0]
        yield arc
