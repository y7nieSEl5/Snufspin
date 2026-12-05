"""Single-camera evidence and reconstruction around a marked first bounce."""

from bisect import bisect_left
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares

from .calibration import Camera
from .flight import FlightFit, _GRAVITY, _MIN_POINTS, _MIN_SPAN_S, fit_flight
from .pipeline import MetricPoint, MetricTrack
from .tracking import BallPoint, index_ball_points
from .video import Video

_POST_WINDOW_S = 0.15
_MIN_OUTGOING_POINTS = 4
_MIN_OUTGOING_SPAN_S = 0.045
_BALL_RADIUS_M = 0.033


@dataclass(frozen=True)
class OutgoingEvidence:
    last_frame: int
    observed: tuple[BallPoint, ...]
    usable: tuple[BallPoint, ...]


def outgoing_evidence(video: Video, points: tuple[BallPoint, ...], bounce_frame: int) -> OutgoingEvidence:
    """Select a short coherent outgoing run from measured or manual source pixels."""
    return _outgoing_evidence(video, index_ball_points(video, points), bounce_frame)


def _outgoing_evidence(video, by_frame, bounce_frame):
    after = video.time_at(bounce_frame) + _POST_WINDOW_S
    times = video.timestamps_s
    edge = bisect_left(times, after, lo=bounce_frame)
    nearest = min((max(bounce_frame, edge - 1), min(len(times) - 1, edge)), key=lambda i: abs(times[i] - after))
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


def _arc(position, velocity, elapsed):
    return position + elapsed[:, None] * velocity + 0.5 * elapsed[:, None] ** 2 * _GRAVITY


def _ray_velocity(camera, position, pixels, elapsed):
    directions = np.array([camera.pixel_ray(pixel)[1] for pixel in pixels])
    projectors = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    offsets = camera.center - position - 0.5 * elapsed[:, None] ** 2 * _GRAVITY
    design = elapsed[:, None, None] * projectors
    rhs = np.einsum("ijk,ik->ij", projectors, offsets)
    velocity, *_ = np.linalg.lstsq(design.reshape(-1, 3), rhs.ravel(), rcond=None)
    return velocity


def fit_bounce_flight(video: Video, camera: Camera, points: tuple[BallPoint, ...], start_frame: int,
                      end_frame: int, bounce_frame: int, *, fixed_time: bool = False) -> FlightFit:
    """Fit two arcs at a shared ground contact; report speed support on the incoming arc."""
    start_s, end_s, marked_s = (video.time_at(frame) for frame in (start_frame, end_frame, bounce_frame))
    if not start_s < end_s < marked_s:
        raise ValueError("incoming interval must end before the marked bounce")
    by_frame = index_ball_points(video, points)
    outgoing = _outgoing_evidence(video, by_frame, bounce_frame)
    method = "bounce_two_arcs_fixed_time_v1" if fixed_time else "bounce_two_arcs_v1"
    diagnostics = {"method": method, "start_frame": start_frame, "end_frame": end_frame,
                   "marked_bounce_frame": bounce_frame, "outgoing_window_last_frame": outgoing.last_frame,
                   "outgoing_observed_frames": [p.frame for p in outgoing.observed],
                   "outgoing_candidate_frames": [p.frame for p in outgoing.usable]}

    def reject(reason):
        return FlightFit(None, {**diagnostics, "status": "unresolved", "reason": reason})

    if not outgoing.usable:
        return reject("insufficient_outgoing_evidence")

    incoming = tuple(by_frame[i] for i in range(start_frame, end_frame + 1)
                     if i in by_frame and by_frame[i].provenance in {"measured", "manual"})
    diagnostics["observed_frames"] = [p.frame for p in incoming]
    if len(incoming) < _MIN_POINTS:
        return reject("insufficient_incoming_evidence")

    def arrays(observations):
        return (np.array([video.time_at(p.frame) - marked_s for p in observations]),
                np.array([(p.x_px, p.y_px) for p in observations]))

    pre_t, pre_pixels = arrays(incoming)
    post_t, post_pixels = arrays(outgoing.usable)
    if np.ptp(pre_t) < _MIN_SPAN_S:
        return reject("insufficient_incoming_evidence")
    # Use the existing tracker inliers when available, including flights rejected
    # only because the unconstrained path crosses the court.
    baseline = fit_flight(video, camera, incoming, start_frame, end_frame)
    support = set(baseline.diagnostics.get("inlier_frames", ()))
    core = np.array([p.frame in support for p in incoming])
    if np.count_nonzero(core) < _MIN_POINTS or np.ptp(pre_t[core]) < _MIN_SPAN_S:
        core = np.ones(len(incoming), dtype=bool)
    diagnostics["incoming_fit_frames"] = [p.frame for p, selected in zip(incoming, core) if selected]
    cutoff = max(3.0, video.width / 240)

    # The measured center at impact is a seed. A missing or displaced center
    # uses a short image-space extrapolation of the outgoing run instead.
    design = np.column_stack((np.ones(len(post_t)), post_t))
    extrapolated = np.linalg.lstsq(design, post_pixels, rcond=None)[0][0]
    mark = by_frame.get(bounce_frame)
    guesses = []
    if mark is not None and mark.provenance in {"measured", "manual"}:
        pixel = np.array((mark.x_px, mark.y_px))
        if np.linalg.norm(pixel - extrapolated) <= 4 * cutoff:
            guesses.append((pixel, "tracker_at_mark"))
    guesses.append((extrapolated, "outgoing_extrapolation"))
    for pixel, source in guesses:
        origin, direction = camera.pixel_ray(pixel)
        if direction[2] < 0 and origin[2] > _BALL_RADIUS_M:
            bounce_position = origin + (_BALL_RADIUS_M - origin[2]) / direction[2] * direction
            diagnostics["bounce_seed_source"] = source
            diagnostics["bounce_seed_pixel"] = pixel.tolist()
            break
    else:
        return reject("no_forward_bounce_seed")

    v_in = _ray_velocity(camera, bounce_position, pre_pixels[core], pre_t[core])
    v_out = _ray_velocity(camera, bounce_position, post_pixels, post_t)
    v_in[2] = min(v_in[2], -1e-4)

    # Gravity makes height concave. Keeping the last outgoing center above the
    # ball-radius plane keeps the entire observed outgoing arc above that plane.
    def minimum_outgoing_vz(shift):
        return -0.5 * _GRAVITY[2] * (post_t[-1] - shift)

    v_out[2] = max(v_out[2] - minimum_outgoing_vz(0.), 1e-4)
    seed = np.r_[bounce_position[:2], v_in, v_out]
    lower = np.array([-np.inf] * 8)
    upper = np.array([np.inf] * 8)
    lower[7], upper[4] = 0., 0.

    def as_arc(params, incoming_arc):
        shift = float(params[8]) if len(params) == 9 else 0.
        if incoming_arc:
            return shift, params[2:5]
        return shift, params[5:8] + np.array([0., 0., minimum_outgoing_vz(shift)])

    def predict(params, times, incoming_arc):
        position = np.r_[params[:2], _BALL_RADIUS_M]
        shift, velocity = as_arc(params, incoming_arc)
        return _arc(position, velocity, times - shift)

    def pixel_errors(params, times, pixels, incoming_arc):
        xyz = predict(params, times, incoming_arc)
        front = camera.depth(xyz) > 1e-4
        errors = np.full_like(pixels, video.width, dtype=float)
        if np.any(front):
            errors[front] = camera.project(xyz[front]) - pixels[front]
        return errors

    def residuals(params):
        return np.r_[pixel_errors(params, pre_t[core], pre_pixels[core], True).ravel(),
                     pixel_errors(params, post_t, post_pixels, False).ravel()]

    def refine(initial, bounds):
        return least_squares(residuals, initial, bounds=bounds, loss="soft_l1", f_scale=cutoff / 2,
                             x_scale="jac", max_nfev=150)

    result = refine(seed, (lower, upper))
    if not fixed_time:
        # A free contact can move to either adjacent exposure without changing
        # which observations are assigned to the incoming and outgoing arcs.
        earliest = video.time_at(bounce_frame - 1) - marked_s
        latest = video.time_at(bounce_frame + 1) - marked_s
        result = refine(np.r_[result.x, 0.], (np.r_[lower, earliest], np.r_[upper, latest]))
    if not result.success:
        return reject("pixel_refinement_did_not_converge")
    # Position, velocity and time have different units. Assess identifiability
    # after normalizing the pixel sensitivity of each parameter.
    sensitivity = np.linalg.norm(result.jac, axis=0)
    if np.any(sensitivity == 0):
        return reject("ill_conditioned_camera_rays")
    singular = np.linalg.svd(result.jac / sensitivity, compute_uv=False)
    diagnostics["scaled_jacobian_condition"] = float(singular[0] / singular[-1]) if singular[-1] > 0 else None
    if singular[-1] <= 0 or singular[0] > 1e5 * singular[-1]:
        return reject("ill_conditioned_camera_rays")

    errors_in = np.linalg.norm(pixel_errors(result.x, pre_t, pre_pixels, True), axis=1)
    errors_out = np.linalg.norm(pixel_errors(result.x, post_t, post_pixels, False), axis=1)
    keep_in, keep_out = errors_in <= cutoff, errors_out <= cutoff
    inliers = [p.frame for p, keep in zip(incoming, keep_in) if keep]
    outgoing_inliers = [p.frame for p, keep in zip(outgoing.usable, keep_out) if keep]
    diagnostics.update(inlier_frames=inliers, outgoing_inlier_frames=outgoing_inliers,
                       incoming_median_reprojection_px=float(np.median(errors_in)),
                       outgoing_median_reprojection_px=float(np.median(errors_out)))
    if (len(inliers) < max(_MIN_POINTS, 0.6 * len(incoming))
            or np.ptp(pre_t[keep_in]) < max(_MIN_SPAN_S, 0.5 * np.ptp(pre_t))):
        return reject("insufficient_incoming_fit_support")
    if (len(outgoing_inliers) < max(_MIN_OUTGOING_POINTS, 0.6 * len(outgoing.usable))
            or np.ptp(post_t[keep_out]) < _MIN_OUTGOING_SPAN_S):
        return reject("insufficient_outgoing_fit_support")

    params = result.x
    position = np.r_[params[:2], _BALL_RADIUS_M]
    shift, velocity_in = as_arc(params, incoming_arc=True)
    _, velocity_out = as_arc(params, incoming_arc=False)
    frames = range(inliers[0], inliers[-1] + 1)
    samples_at = np.array([video.time_at(i) - marked_s for i in frames])
    xyz = predict(params, samples_at, True)
    outgoing_xyz = predict(params, post_t[keep_out], False)
    if (velocity_in[2] >= -1e-6 or velocity_out[2] <= 1e-6
            or np.any(camera.depth(np.vstack((xyz, position, outgoing_xyz))) <= 0)):
        return reject("implausible_bounce_fit")

    diagnostics.update(status="accepted", bounce_time_s=marked_s + shift, bounce_time_offset_ms=1000 * shift,
                       bounce_position_m=position.tolist(), incoming_velocity_at_bounce_m_s=velocity_in.tolist(),
                       outgoing_velocity_at_bounce_m_s=velocity_out.tolist())
    if not fixed_time:
        diagnostics["bounce_time_at_limit"] = min(shift - earliest, latest - shift) < 1e-5
    samples = tuple(MetricPoint(i, *map(float, p)) for i, p in zip(frames, xyz))
    return FlightFit(MetricTrack(method, samples), diagnostics)


def fit_flight_with_bounce(video: Video, camera: Camera, points: tuple[BallPoint, ...], start_frame: int,
                           end_frame: int, bounce_frame: int, *, fixed_time: bool = False) -> FlightFit:
    """Try the bounce reconstruction, falling back to the existing airborne fitter."""
    attempt = fit_bounce_flight(video, camera, points, start_frame, end_frame, bounce_frame, fixed_time=fixed_time)
    if attempt.track is not None:
        return FlightFit(attempt.track, {**attempt.diagnostics, "used_fallback": False})
    fallback = fit_flight(video, camera, points, start_frame, end_frame)
    return FlightFit(fallback.track, {**fallback.diagnostics, "used_fallback": True,
                                     "bounce_attempt": attempt.diagnostics})
