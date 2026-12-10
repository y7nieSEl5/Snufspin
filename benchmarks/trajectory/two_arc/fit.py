"""Fit an incoming Magnus spline and a gravity/drag rebound from observations."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from snufspin.outgoing import coherent_run
from .ad_examples import G, RADIUS, WINDOWS
from magnus import BASIS, objective, observation_inputs, solve
from refinement import Curve

XY_MIN = np.array([-10., -12.])
XY_MAX = np.array([34., 23.])
VELOCITY_MIN = np.array([-65., -65., 0.])
VELOCITY_MAX = np.array([65., 65., 30.])
REBOUND_MIN = np.array([0., -65., 0.])
REBOUND_HEADING_SD = np.deg2rad(8.)  # AD validation selection, not a universal surface distribution.
REBOUND_HEADING_WEIGHT = 1.


@dataclass(frozen=True)
class BouncePolicy:
    """Experimental coupling settings; defaults preserve the deployed refiner."""
    heading_weight: float = REBOUND_HEADING_WEIGHT
    heading_sd_deg: float = 8.
    relative_speed_bounds: bool = False


def local_rebound(before, parameters, relative):
    """Local velocity and its derivatives; optional ratios track the fitted incoming velocity."""
    if not relative:
        return parameters, np.zeros((3, 3)), np.eye(3)
    h = max(np.linalg.norm(before[:2]), 1e-6)
    z = max(abs(before[2]), 1e-6)
    scale = np.array([h, .35*h + 1.5, z])
    ds = np.zeros((3, 3))
    if np.linalg.norm(before[:2]) > 1e-6:
        ds[:2, :2] = np.outer([1., .35], before[:2]/h)
    if abs(before[2]) > 1e-6:
        ds[2, 2] = np.sign(before[2])
    return parameters * scale, parameters[:, None] * ds, np.diag(scale)


def rebound_heading_prior(local, policy=None):
    forward, lateral = local[0] + .001, local[1]
    scale = (np.sqrt(REBOUND_HEADING_WEIGHT) / REBOUND_HEADING_SD if policy is None else
             np.sqrt(policy.heading_weight) / np.deg2rad(policy.heading_sd_deg))
    residual = scale * np.arctan2(lateral, forward)
    derivative = scale * np.array([-lateral, forward, 0.]) / (forward**2 + lateral**2)
    return residual, derivative


def rebound_frame(before):
    """Columns are forward, left and up at the incoming impact, in court axes."""
    forward = before[:2] / max(np.linalg.norm(before[:2]), 1e-8)
    return np.array([[forward[0], -forward[1], 0.],
                     [forward[1], forward[0], 0.], [0., 0., 1.]])


def rebound_velocity(before, local):
    """World velocity and derivatives with respect to incoming and local velocity."""
    frame = rebound_frame(before)
    speed = np.linalg.norm(before[:2])
    df = ((np.eye(2) - np.outer(frame[:2, 0], frame[:2, 0])) / speed
          if speed > 1e-8 else np.eye(2) / 1e-8)
    jac = np.zeros((3, 3))
    jac[:2, :2] = np.array([[local[0], -local[1]], [local[1], local[0]]]) @ df
    return frame @ local, jac, frame


def forward_rebound(before, after):
    horizontal = np.linalg.norm(before[:2])
    # As in Rust, do not accept a degenerate heading or an active zero-forward bound.
    return horizontal > 1e-8 and before[:2] @ after[:2] / horizontal > .02


@dataclass
class Incoming:
    span: tuple
    controls: np.ndarray

    def basis(self, t):
        start, end = self.span
        at = np.clip(t, start, end)
        u = (at - start) / (end - start)
        derivative = BASIS(u, 1) / (end - start)
        return BASIS(u) + np.asarray(t - at)[..., None] * derivative, derivative

    def at(self, t):
        basis, derivative = self.basis(t)
        return basis @ self.controls, derivative @ self.controls

    def acceleration_basis(self, t):
        start, end = self.span
        if t < start or t > end:
            return np.zeros(6)  # The endpoint tangent extrapolation is linear.
        return BASIS((t-start)/(end-start), 2) / (end-start)**2


@dataclass
class Rebound:
    time: float
    xy: np.ndarray
    velocity: np.ndarray
    drag: float

    def at(self, t):
        return integrate(self.velocity, np.asarray(t) - self.time, self.drag) + np.r_[self.xy, RADIUS]


@dataclass
class Fit:
    incoming: Incoming
    time: float
    rebound: Rebound | None = None
    status: str = "accepted"


def select(detections, marked, window, width, *, stop_time=None):
    """Select within one flight; stop_time is an optional observed next-hit/bounce boundary."""
    observed = [d for d in detections if d["provenance"] in {"manual", "measured"}
                and 1e-8 < d["time_s"] - marked <= WINDOWS[window] + 1e-8
                and (stop_time is None or d["time_s"] < stop_time)]
    if not observed:
        return observed, []
    elapsed = np.array([d["time_s"] - marked for d in observed])
    frames = np.array([d["frame"] for d in observed])
    pixels = np.array([d["pixel"] for d in observed])
    limit = np.searchsorted(elapsed, .150 + 1e-8, side="right")
    short = window == "50"
    chosen = coherent_run(frames[:limit], elapsed[:limit], pixels[:limit], width,
                          min_points=3 if short else 4, min_span_s=.025 if short else .045,
                          latest_start_s=.025 if short else .075)
    if WINDOWS[window] > .150 and len(chosen):
        # Extend the short linear gate in local overlapping runs, allowing the
        # long track to curve. Two shared detections must connect each run.
        while chosen[-1] < len(frames)-1:
            start = chosen[-3]
            stop = np.searchsorted(elapsed, elapsed[start] + .150 + 1e-8, side="right")
            block = slice(start, stop)
            next_run = start + coherent_run(frames[block], elapsed[block]-elapsed[start],
                                            pixels[block], width)
            if len(np.intersect1d(chosen, next_run)) < 2 or next_run[-1] <= chosen[-1]:
                break
            chosen = np.r_[chosen, next_run[next_run > chosen[-1]]]
    return observed, [observed[i] for i in chosen]


def integrate(velocity, elapsed, drag):
    """RK4 for p'=v, v'=g - drag |v| v. Supports batches and complex-step derivatives."""
    steps = max(1, int(np.ceil(np.max(np.abs(elapsed)) / .050)))
    dt = elapsed[..., None] / steps
    v = np.broadcast_to(velocity, (*elapsed.shape, 3))
    p = np.zeros_like(v)

    def acceleration(vel):
        return G - drag * np.sqrt(np.sum(vel*vel, axis=-1, keepdims=True)) * vel

    for _ in range(steps):
        a1 = acceleration(v)
        v2 = v + dt/2 * a1
        a2 = acceleration(v2)
        v3 = v + dt/2 * a2
        a3 = acceleration(v3)
        v4 = v + dt * a3
        a4 = acceleration(v4)
        p = p + dt/6 * (v + 2*v2 + 2*v3 + v4)
        v = v + dt/6 * (a1 + 2*a2 + 2*a3 + a4)
    return p


class ReboundProblem:
    def __init__(self, camera, selected, drag):
        self.t = np.array([d["time_s"] for d in selected])
        self.pixels = np.array([d["pixel"] for d in selected])
        self.origin = np.asarray(camera["position_m"])
        self.rotation = np.asarray(camera["world_to_camera"])
        self.focal = np.asarray(camera["focal_px"])
        self.principal = np.asarray(camera["principal_px"])
        self.drag = drag
        rays = np.column_stack(((self.pixels-self.principal)/self.focal, np.ones(len(selected))))
        rays = rays @ self.rotation
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        self.projectors = np.eye(3) - rays[:, :, None] * rays[:, None, :]
        confidence = np.array([1. if d["confidence"] is None else d["confidence"] for d in selected])
        self.weights = np.sqrt(confidence / max(confidence.sum(), 1e-8))

    def xy_seed(self, time):
        design = np.column_stack((np.ones(len(self.t)), self.t-time))
        pixel = np.linalg.lstsq(design, self.pixels, rcond=None)[0][0]
        ray = np.r_[(pixel-self.principal)/self.focal, 1.] @ self.rotation
        if ray[2] >= -1e-6 or self.origin[2] <= RADIUS:
            return None
        return self.origin[:2] + (RADIUS-self.origin[2]) * ray[:2] / ray[2]

    def velocity_seed(self, xy, time):
        elapsed = self.t - time
        offsets = self.origin - np.r_[xy, RADIUS] - .5 * elapsed[:, None]**2 * G
        design = elapsed[:, None, None] * self.projectors
        rhs = np.einsum("nij,nj->ni", self.projectors, offsets)
        return np.clip(np.linalg.lstsq(design.reshape(-1, 3), rhs.ravel(), rcond=None)[0],
                       VELOCITY_MIN + .001, VELOCITY_MAX - .001)

    def prediction(self, params):
        xy, velocity, time = params[..., :2], params[..., 2:5], params[..., 5]
        elapsed = self.t.reshape((-1,) + (1,)*time.ndim) - time
        anchor = np.concatenate((xy, np.full((*time.shape, 1), RADIUS)), axis=-1)
        p = anchor + integrate(velocity, elapsed, self.drag)
        view = (p-self.origin) @ self.rotation.T
        # A depth floor keeps trial projections finite. Acceptance checks actual depth.
        z = np.where(view[..., 2:3].real > .05, view[..., 2:3], .05)
        return p, view[..., 2], view[..., :2] / z * self.focal + self.principal

    def residual(self, params):
        _, depth, pixels = self.prediction(params)
        shape = (len(self.t),) + (1,)*(pixels.ndim-2)
        weights = self.weights.reshape(shape)
        err = (pixels-self.pixels.reshape((*shape, 2))) / 3.
        robust = err * np.sqrt(2. / (np.sqrt(1. + err*err) + 1.))
        behind = np.where(depth.real < .05, (.05-depth)*10., 0.)
        # Keep x/y adjacent in the residual even when differentiating a batch
        # of perturbed parameter vectors. The remaining axes index that batch.
        reprojection = np.moveaxis(robust*weights[..., None], -1, 1)
        return np.concatenate((reprojection.reshape(-1, *params.shape[:-1]), behind*weights), axis=0)

    def jacobian(self, params):
        return self.residual(params + 1e-25j*np.eye(6)).imag / 1e-25

    def accepted(self, params, solution):
        p, depth, _ = self.prediction(params)
        return (solution.success and np.min(depth) > .05 and p[:, 2].min() >= RADIUS - .08
                and params[4] > .02 and np.linalg.norm(params[2:5]) < 70.)

    def fit(self, xy, time, movable_xy):
        fixed = np.r_[xy, self.velocity_seed(xy, time), time]
        coords = slice(0 if movable_xy else 2, 5)
        low, high = np.r_[XY_MIN, VELOCITY_MIN], np.r_[XY_MAX, VELOCITY_MAX]

        def params(x):
            p = fixed.copy()
            p[coords] = x
            return p

        solve_out = least_squares(lambda x: self.residual(params(x)), np.clip(fixed[coords], low[coords], high[coords]),
                                  jac=lambda x: self.jacobian(params(x))[:, coords],
                                  bounds=(low[coords], high[coords]), x_scale="jac", max_nfev=70)
        p = params(solve_out.x)
        if self.accepted(p, solve_out):
            return Rebound(time, p[:2], p[2:5], self.drag)
        return None


class IncomingProblem:
    def __init__(self, row, mark, config):
        curve = Curve(row["supported"])
        self.start, self.end = curve.start, curve.end
        self.marked, self.sigma = mark["time_s"], mark["sigma_s"]
        self.inputs = observation_inputs(row, curve, self.marked, self.sigma)
        cal, weight, prior = config
        spin = row["spin_predicted"]
        controls, self.converged = solve(self.inputs, spin, cal, weight, prior)
        self.frozen = Incoming((self.start, self.end), controls)
        self.frozen_fit = Fit(self.frozen, self.marked)
        self.objective = objective(self.inputs, spin, cal, weight, prior, soft_contact=False)
        self.pivot = 3 * np.argmax(np.abs(self.frozen.basis(self.marked)[0])) + 2
        self.free = np.arange(18) != self.pivot
        self.free_mapping = np.eye(18)[:, self.free]
        self.last_detection = max(d["time_s"] for d in row["detections"]
                                  if self.start <= d["time_s"] <= self.end)
        self.half_interval = mark["half_interval_s"]
        self.drag = cal["drag"]

    def incoming_controls(self, time, free_values):
        event, derivative = self.frozen.basis(time)
        controls = np.zeros(18)
        controls[self.free] = free_values
        pivot_weight = event[self.pivot // 3]
        weights_z = np.kron(event, [0., 0., 1.])
        controls[self.pivot] = (RADIUS - weights_z @ controls) / pivot_weight
        mapping = self.free_mapping.copy()
        mapping[self.pivot] = -weights_z[self.free] / pivot_weight
        time_deriv = np.zeros(18)
        time_deriv[self.pivot] = -(derivative @ controls.reshape(6, 3)[:, 2]) / pivot_weight
        return controls, event, derivative, mapping, time_deriv

    def hard_contact(self, time=None):
        time = self.marked if time is None else time

        def residual(x, jac=False):
            c, _, _, mapping, _ = self.incoming_controls(time, x)
            return self.objective(c, True) @ mapping if jac else self.objective(c, False)

        result = least_squares(residual, self.frozen.controls.ravel()[self.free],
                               jac=lambda x: residual(x, True), method="lm", max_nfev=80)
        c = self.incoming_controls(time, result.x)[0].reshape(6, 3)
        incoming = Incoming(self.frozen.span, c)
        valid = result.success and self.plausible(incoming, time)
        return Fit(incoming, time, status="accepted" if valid else "unresolved")

    def plausible(self, incoming, time):
        p, v = incoming.at(time)
        q = np.vstack((self.inputs["b"] @ incoming.controls, p)) - self.inputs["center"]
        return v[2] < 0 and np.linalg.norm(v) < 85. and np.all(q @ self.inputs["rot"][2] > .05)

    def shared(self, out, seed_xy, policy=None):
        low = max(self.marked - self.half_interval, self.last_detection)
        high = min(self.marked + self.half_interval, out.t[0])
        if self.half_interval and high < low:
            return None
        free_time = self.half_interval and high - low > 1e-8
        t0 = float(np.clip(self.marked, low, high)) if self.half_interval else self.marked
        start = self.frozen.controls.copy()
        b = self.frozen.basis(t0)[0]
        start[:, :2] += np.outer(b / (b@b), seed_xy - b @ start[:, :2])
        n = int(self.free.sum())
        before = self.frozen.basis(t0)[1] @ start
        velocity = rebound_frame(before).T @ out.velocity_seed(seed_xy, t0)
        relative = policy is not None and policy.relative_speed_bounds
        vlow, vhigh = (np.array([.25, -1., .40]), np.array([1.05, 1., .95])) if relative else (REBOUND_MIN, VELOCITY_MAX)
        if relative:
            velocity /= local_rebound(before, np.ones(3), True)[0]
        velocity = np.clip(velocity, vlow + .001, vhigh - .001)

        def decode(x):
            t = x[-1] if free_time else t0
            controls, b, db, mapping, dt = self.incoming_controls(t, x[:n])
            c = controls.reshape(6, 3)
            local, _, _ = local_rebound(db @ c, x[n:n+3], relative)
            velocity, _, _ = rebound_velocity(db @ c, local)
            params = np.r_[b @ c[:, :2], velocity, t]
            return controls, params, b, db, mapping, dt

        def residual(x, jac=False):
            controls, p, b, db, mapping, dt = decode(x)
            c = controls.reshape(6, 3)
            local, dl_before, dl_parameters = local_rebound(db @ c, x[n:n+3], relative)
            if not jac:
                timing = [(p[5] - self.marked) / self.sigma] if free_time else []
                return np.r_[self.objective(controls, False), out.residual(p),
                             rebound_heading_prior(local, policy)[0], timing]
            n_params = len(x)
            dc = np.zeros((18, n_params))
            dc[:, :n] = mapping
            dp = np.zeros((6, n_params))
            dp[:2, :n] = np.kron(b, np.eye(3))[:2] @ mapping
            if free_time:
                dc[:, -1] = dt
                dp[:2, -1] = db @ controls.reshape(6, 3)[:, :2]
                dp[5, -1] = 1.
            d_before = np.kron(db, np.eye(3)) @ dc
            if free_time:
                d_before[:, -1] += self.frozen.acceleration_basis(p[5]) @ c
            d_local = dl_before @ d_before
            d_local[:, n:n+3] += dl_parameters
            _, dv, frame = rebound_velocity(db @ c, local)
            dp[2:5] = dv @ d_before + frame @ d_local
            j = np.vstack((self.objective(controls, True) @ dc, out.jacobian(p) @ dp))
            heading = np.zeros((1, n_params))
            heading[0] = rebound_heading_prior(local, policy)[1] @ d_local
            j = np.vstack((j, heading))
            if free_time:
                timing = np.zeros((1, n_params))
                timing[0, -1] = 1./self.sigma
                j = np.vstack((j, timing))
            return j

        x0 = np.r_[start.ravel()[self.free], velocity]
        lower = np.r_[np.full(n, -np.inf), vlow]
        upper = np.r_[np.full(n, np.inf), vhigh]
        if free_time:
            x0, lower, upper = np.r_[x0, t0], np.r_[lower, low], np.r_[upper, high]
        result = least_squares(residual, x0, jac=lambda x: residual(x, True), bounds=(lower, upper),
                               x_scale="jac", max_nfev=70)
        c, p, *_ = decode(result.x)
        fitted = Incoming(self.frozen.span, c.reshape(6, 3))
        if (not out.accepted(p, result) or not self.plausible(fitted, p[5])
                or not forward_rebound(fitted.at(p[5])[1], p[2:5])):
            return None
        delta = out.prediction(p)[2] - out.pixels
        incoming_pixels = self.objective(c, False)[:2*len(self.inputs["b"])]
        errors = dict(incoming_px=float(3*np.linalg.norm(incoming_pixels)),
                      outgoing_px=float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))))
        boundary = bool(free_time and min(p[5]-low, high-p[5]) < .0002)
        return Fit(fitted, p[5], Rebound(p[5], p[:2], p[2:5], self.drag)), float(result.cost), errors, boundary


def fit_tracks(row, problem, hard, selected, policy=None):
    """Fit all three arms. No 3D reference is accepted at this entry point."""
    time = problem.marked
    frozen = problem.frozen_fit
    if not selected:
        return {name: Fit(frozen.incoming, time, status="insufficient_outgoing")
                for name in ("independent", "locked", "shared")}, {}
    out = ReboundProblem(row["camera"], selected, problem.drag)
    baseline_xy = frozen.incoming.at(time)[0][:2]
    external_xy = out.xy_seed(time)
    locked = out.fit(baseline_xy, time, movable_xy=False)
    independent = out.fit(external_xy if external_xy is not None else baseline_xy, time, movable_xy=True)
    starts = {"incoming": problem.shared(out, baseline_xy, policy)}
    if external_xy is not None:
        starts["outgoing"] = problem.shared(out, np.clip(external_xy, XY_MIN, XY_MAX), policy)
    valid = {name: result for name, result in starts.items() if result is not None}
    shared, diagnostics = Fit(frozen.incoming, time, status="unresolved"), {
        "starts": {name: None if result is None else dict(xy_m=result[0].rebound.xy.tolist(),
                    cost=result[1], **result[2])
                   for name, result in starts.items()}}
    if valid:
        chosen = min(valid, key=lambda key: valid[key][1])
        shared, _, _, boundary = valid[chosen]
        diagnostics.update(chosen_seed=chosen, timing_boundary=boundary)
    if len(valid) == 2:
        fit_a, cost_a, error_a, _ = valid["incoming"]
        fit_b, cost_b, error_b, _ = valid["outgoing"]
        diagnostics.update(seed_separation_m=float(np.linalg.norm(fit_a.rebound.xy - fit_b.rebound.xy)),
                           seed_cost_gap=float(abs(cost_a-cost_b)),
                           seed_pixel_rms_gap=max(abs(error_a[k]-error_b[k]) for k in error_a))
    return dict(independent=Fit(hard.incoming, time, independent,
                                hard.status if independent is not None else "unresolved"),
                locked=Fit(frozen.incoming, time, locked, "accepted" if locked else "unresolved"),
                shared=shared), diagnostics
