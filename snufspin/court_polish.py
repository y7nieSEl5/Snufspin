"""Local camera refinement from fixed-camera paint and optional net observations."""

import cv2
import numpy as np
from scipy.optimize import least_squares

from .calibration import Camera, Intrinsics
from .court import DOUBLES_WIDTH, LENGTH
from .court_paint import _ridge_strength, _sample_segment
from .line_court import _PAINT

GROUND = np.dstack((_PAINT, np.zeros(_PAINT.shape[:2])))
# Approximate each half of a doubles net by a straight span to the center strap.
NET = np.array([[[LENGTH / 2, DOUBLES_WIDTH / 2, .914], [LENGTH / 2, y, 1.07]]
                for y in (-.914, DOUBLES_WIDTH + .914)])


def ridge_points(gray, endpoints, radius):
    """Locate subpixel maxima of local contrast normal to a projected segment."""
    points, normal, _ = _sample_segment(endpoints, *gray.shape[::-1], step=5)
    if len(points) < 12:
        return None
    values = _ridge_strength(gray, points, normal, radius + 1)
    offsets = np.arange(-radius, radius + 1)
    peaks = 1 + np.argmax(values[:, 1:-1] - abs(offsets) * .5, axis=1)
    left, center, right = values[np.arange(len(points))[:, None], peaks[:, None] + [-1, 0, 1]].T
    good = (center >= 12) & (center >= left) & (center >= right)
    if good.mean() < .35 or np.ptp(np.flatnonzero(good)) < .5 * len(points):
        return None
    delta = .5 * (right - left) / np.maximum(2 * center - left - right, 1e-6)
    shift = peaks - radius - 1 + delta.clip(-.5, .5)
    observed = points[good] + shift[good, None] * normal
    return observed[np.linspace(0, len(observed) - 1, min(40, len(observed)), dtype=int)]


def polish(camera, gray, *, up=None, net=False):
    """Alternate ridge association and robust point-to-line fitting in rectified pixels."""
    K = camera.intrinsics.K
    params = np.r_[cv2.Rodrigues(camera.R)[0].ravel(), camera.t]
    if up is not None:
        params = np.r_[params, 0.]
    result = camera
    diagnostics = {"passes": []}
    for scale in (240, 480, 960):
        radius = max(2, round(gray.shape[1] / scale))
        model, groups = [], []
        for line in GROUND:
            samples = ridge_points(gray, result.project(line), radius)
            if samples is not None:
                model.append(line)
                groups.append(samples)
        if min(sum(line[0, axis] == line[1, axis] for line in model) for axis in (0, 1)) < 2:
            break
        count = len(groups)
        if net and np.all(result.depth(NET) > 0):
            halves = [ridge_points(gray, result.project(line), min(radius, 5)) for line in NET]
            if all(points is not None and len(points) >= 12 for points in halves):
                model.extend(NET)
                groups.extend(halves)
        observed = np.vstack(groups)
        ids = np.repeat(np.arange(len(groups)), list(map(len, groups)))
        weights = np.where(ids < count, 1., .35)
        xyz = np.array(model)

        def matrix(x):
            k = K.copy()
            if up is not None:
                k[0, 0] *= np.exp(x[6])
                k[1, 1] *= np.exp(x[6])
            return k

        def residual(x):
            rotation = cv2.Rodrigues(x[:3])[0]
            projected = (xyz @ rotation.T + x[3:6]) @ matrix(x).T
            lines = np.cross(projected[:, 0], projected[:, 1])
            lines /= np.maximum(np.linalg.norm(lines[:, :2], axis=1, keepdims=True), 1e-10)
            distance = (np.sum(observed * lines[ids, :2], axis=1) + lines[ids, 2]) * weights
            if up is None:
                return distance
            return np.r_[distance, x[6] / .12, (rotation[:, 2] - up) / np.deg2rad(2)]

        fit = least_squares(residual, params, loss="soft_l1", f_scale=1.5, max_nfev=80)
        if not fit.success or np.linalg.matrix_rank(fit.jac) < len(params):
            break
        if up is not None and abs(fit.x[6]) > .25:
            break
        candidate = Camera(Intrinsics(matrix(fit.x)), cv2.Rodrigues(fit.x[:3])[0], fit.x[3:6])
        if candidate.center[2] <= 0 or np.any(candidate.depth(GROUND) <= 0):
            break
        params, result = fit.x, candidate
        diagnostics["passes"].append({"paint_lines": count, "net": len(groups) > count,
                                      "focal_px": float(result.intrinsics.K[0, 0])})
    return result, diagnostics


def refine_k1(background, segments, intrinsics):
    """Constrain one radial coefficient by straightness of long paint ridges."""
    gray = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    curves = []
    for line in segments:
        if np.linalg.norm(line[1] - line[0]) < gray.shape[1] * .25:
            continue
        points = ridge_points(gray, line, max(6, round(gray.shape[1] / 100)))
        if points is not None:
            curves.append(intrinsics.distort(points))
    if len(curves) < 2:
        return intrinsics
    prior = intrinsics.distortion[0]

    def objective(x):
        lens = Intrinsics(intrinsics.K, [x[0], 0, 0, 0])
        errors = []
        for curve in curves:
            points = lens.undistort(curve)
            centered = points - points.mean(axis=0)
            normal = np.linalg.svd(centered, full_matrices=False)[2][-1]
            errors.extend(centered @ (normal if normal[np.argmax(abs(normal))] >= 0 else -normal))
        return np.r_[errors, (x[0] - prior) / .04]

    fit = least_squares(objective, [prior], bounds=(prior - .08, prior + .08), loss="soft_l1")
    return Intrinsics(intrinsics.K, [fit.x[0], 0, 0, 0]) if fit.success else intrinsics


def median_paint_segments(image):
    """Propose distinct bright lines when the learned segments miss a direction."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    bright = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8))
    lines = cv2.createLineSegmentDetector().detect(cv2.convertScaleAbs(bright, alpha=3))[0]
    if lines is None:
        return np.empty((0, 2, 2))
    lines = lines.reshape(-1, 2, 2).astype(float)
    lengths = np.linalg.norm(lines[:, 0] - lines[:, 1], axis=1)
    candidates = []
    for i in np.argsort(-lengths):
        if lengths[i] < .08 * min(gray.shape):
            break
        points = ridge_points(gray, lines[i], 6)
        if points is None:
            continue
        vx, vy, x, y = cv2.fitLine(points, cv2.DIST_WELSCH, 0, .01, .01).ravel()
        axis, origin = np.array([vx, vy]), np.array([x, y])
        segment = origin + ((lines[i] - origin) @ axis)[:, None] * axis
        if np.max(np.linalg.norm(segment - lines[i], axis=1)) > 7:
            continue
        # White paint must stand out in every channel, across most of the fragment.
        normal = np.array([-vy, vx])
        grid = np.linspace(*segment, 100)[:, None] + np.arange(-10, 11)[None, :, None] * normal
        colors = cv2.remap(image, grid.astype(np.float32), None, cv2.INTER_LINEAR)
        values = colors.min(axis=2).astype(float)
        flanks = np.maximum(values[:, :4].mean(1), values[:, -4:].mean(1))
        strength = values[:, 8:13].max(1) - flanks
        weight = np.mean(np.clip((strength - 12) / 40, 0, 1))
        if weight > .25:
            candidates.append((weight * lengths[i], segment, origin, normal))

    distinct = []
    for _, segment, origin, normal in sorted(candidates, key=lambda item: -item[0]):
        if any(np.max(abs((prev - origin) @ normal)) < 5 for prev in distinct):
            continue
        distinct.append(segment)
        if len(distinct) == 12:
            break
    return np.array(distinct).reshape(-1, 2, 2)
