"""Post-fit range corrections. Arguments contain only checkpoint output and event evidence."""
import numpy as np
from scipy.interpolate import BSpline

KNOTS = [0, 0, 0, 0, 1/3, 2/3, 1, 1, 1, 1]
RADIUS = 0.033


class Curve:
    def __init__(self, fitted):
        self.start, self.end = fitted["span"]
        self.span = self.end - self.start
        self.spline = BSpline(KNOTS, np.array(fitted["controls"]), 3)
        self.derivative = self.spline.derivative()

    def at(self, times):
        t = np.asarray(times)
        boundary = np.clip(t, self.start, self.end)
        u = (boundary - self.start) / self.span
        velocity = self.derivative(u) / self.span
        # Extend the incoming tangent for a short event-time offset beyond observed support.
        return self.spline(u) + (t - boundary)[..., None] * velocity, velocity


def direction(p, origin, mode):
    relative = p - origin
    if mode == "scale":
        return relative
    if mode == "offset":
        return relative / np.linalg.norm(relative, axis=-1, keepdims=True)
    raise ValueError(mode)


def estimate(curve, origin, t_event, mode, prior_sd, sigma_t, soft):
    p, v = curve.at(t_event)
    derivative = direction(p, origin, mode)[2]
    sigma_z2 = RADIUS**2 + (v[2] * sigma_t)**2 if soft else 0.
    if abs(derivative) < 1e-10:
        return None
    return (RADIUS - p[2]) * derivative / (derivative**2 + sigma_z2 / prior_sd**2)


def adjust(points, origin, mode, amount):
    return points + amount * direction(points, origin, mode)
