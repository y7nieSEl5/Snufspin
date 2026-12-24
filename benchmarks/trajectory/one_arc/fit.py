"""Experimental asymmetric one-arc solver. All times are on the shot clock."""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from ..caltennis.geometry import project

NET = 11.885


@dataclass(frozen=True)
class Contact:
    time: float
    player: tuple | None = None
    neighbor: tuple | None = None  # position and velocity at nominal time
    net: bool = False
    timing_sigma: float = .025

    def __post_init__(self):
        if self.net and (self.player is not None or self.neighbor is not None):
            raise ValueError("net termination cannot also be a racket contact")
        if self.timing_sigma <= 0:
            raise ValueError("expected positive time uncertainty")


def shared(fit, t, at_end):
    """Use a short, supported end of a frozen two-arc neighbor, never chain rescues."""
    bounce = fit.get("refined_bounce_s")
    if fit["method"] != "two_arc_ode" or bounce is None:
        return None
    samples = [s for s in fit["samples"] if (s["time_s"] > bounce) == at_end]
    if len(samples) < 4:
        return None
    edge = samples[-1 if at_end else 0]["time_s"]
    if abs(edge-t) > .16:
        return None
    near = [s for s in samples if abs(s["time_s"]-edge) <= .15]
    if len(near) < 4 or near[-1]["time_s"]-near[0]["time_s"] < .045:
        return None
    dt = np.array([s["time_s"]-t for s in near])
    p, v, _ = np.polynomial.polynomial.polyfit(dt, [s["position_m"] for s in near], 2)
    if .1 < p[2] < 3.8 and 2 < np.linalg.norm(v) < 70:
        return p, v


def trajectory(state, horizon):
    # Same SI force law as rust/shot-model/src/physics.rs. Spin is constant
    # in the horizontal left and vertical directions over this one flight.
    vx, vy = state[3:5]
    wx, wy = state[6]*np.array([-vy, vx])/max(np.hypot(vx, vy), 1e-6)
    wz = state[7]

    def ode(_, y):
        u, v, w = y[3:]
        a, b, c = wy*w-wz*v, wz*u-wx*w, wx*v-wy*u
        vv = max(u*u+v*v+w*w, 1e-12)
        s = .033*(a*a+b*b+c*c)**.5/vv
        drag = -.03676*(.57+.15*s)*vv**.5
        lift = .03676*.033/(1+2.2*s)
        return u, v, w, drag*u+lift*a, drag*v+lift*b, drag*w+lift*c-9.80665

    return solve_ivp(ode, (0, horizon), state[:6], rtol=1e-7, atol=1e-8, dense_output=True).sol


def solve(camera, detections, seed, contacts):
    if len(detections) < 6 or len(seed["samples"]) < 4:
        return None
    times = np.array([d["time_s"] for d in detections])
    if np.ptp(times) < .12 or np.any(np.diff(times) <= 0):
        return None
    pixels = np.array([d["pixel"] for d in detections])
    if any(c.net and c.time < times[-1]-.02 for c in contacts):
        return None
    margin = [min(.09, 3*c.timing_sigma) for c in contacts]
    low = min([times[0]]+[c.time-m for c, m in zip(contacts, margin)])
    high = max([times[-1]]+[c.time+m for c, m in zip(contacts, margin)])
    t = np.array([s["time_s"] for s in seed["samples"]])
    xyz = np.array([s["position_m"] for s in seed["samples"]])
    if np.ptp(t) < .1:
        return None
    p, v, _ = np.polynomial.polynomial.polyfit(t-low, xyz, 2)
    spin = np.clip(seed.get("neural_spin_rad_s") or [0., 0.], -350, 350)
    initial = np.r_[p, v, spin, np.zeros(len(contacts))]
    center = np.asarray(camera["position_m"])
    forward = np.asarray(camera["world_to_camera"])[2]

    def residual(x):
        path = trajectory(x, high-low)
        points = path(times-low)[:3].T
        errors = [(project(camera, points)-pixels).ravel()/2,
                  (x[6:8]-spin)/100, (x[3:6]-v)/15,
                  (path(t[0]-low)[:3]-xyz[0])/4,
                  np.minimum(points[:, 2]-.033, 0)/.05,
                  np.minimum((points-center)@forward-1, 0)/.1]
        for c, dt in zip(contacts, x[8:]):
            pos = path(c.time+dt-low)[:3]
            errors.extend([dt/c.timing_sigma, (pos[2]-np.clip(pos[2], .033, 4))/.08])
            if c.net:
                errors.extend([(pos[0]-NET)/.05, max(pos[2]-1.07, 0)/.04,
                               (pos[1]-np.clip(pos[1], -.91, 11.88))/.1])
            if c.player is not None:
                errors.append((pos[:2]-c.player)/.95)
            if c.neighbor is not None:
                point, velocity = c.neighbor
                errors.append((pos-point-dt*velocity)/.30)
        return np.hstack(errors)

    bound = np.r_[[np.inf]*6, 450, 450, margin]
    result = least_squares(residual, initial, bounds=(-bound, bound), loss="soft_l1",
                           x_scale="jac", max_nfev=50)
    if not result.success:
        return None
    path = trajectory(result.x, high-low)
    points = path(times-low)[:3].T
    support = np.mean(np.linalg.norm(project(camera, points)-pixels, axis=1) <= 8.)
    if support < .7 or min(points[:, 2]) < 0 or min((points-center)@forward) <= 0:
        return None
    for c, dt in zip(contacts, result.x[8:]):
        q = path(c.time+dt-low)[:3]
        if not 0 <= q[2] <= 4:
            return None
        if c.net and (abs(q[0]-NET) > .15 or q[2] > 1.07 or not -.91 <= q[1] <= 11.88
                      or c.time+dt < times[-1]-.02):
            return None
        if c.neighbor is not None:
            point, velocity = c.neighbor
            if np.linalg.norm(q-point-dt*velocity) > 1.:
                return None
        if c.player is not None and np.linalg.norm(q[:2]-c.player) > 3:
            return None
    return lambda clock: path(np.asarray(clock)-low)[:3].T
