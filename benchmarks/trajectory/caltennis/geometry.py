"""Refine each stationary camera against court paint and check a reserved crossing."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from snufspin.court import DOUBLES_WIDTH, LANDMARKS, LENGTH, LINES
from snufspin.court_paint import _ridge_strength, _sample_segment

SEGMENTS = np.array([[LANDMARKS[key] for key in ends] for ends in LINES.values()])
HALF_SEGMENTS = SEGMENTS.copy()
HALF_SEGMENTS[:, :, 0] = np.minimum(HALF_SEGMENTS[:, :, 0], LENGTH / 2)
HIDDEN_LINES = {"baseline_b", "service_b"}


def project(camera, xyz):
    rays = (xyz - camera["position_m"]) @ np.asarray(camera["world_to_camera"]).T
    return rays[..., :2] / rays[..., 2:] * camera["focal_px"] + camera["principal_px"]


def rays(camera, pixels):
    xy = (pixels - camera["principal_px"]) / camera["focal_px"]
    direction = np.column_stack((xy, np.ones(len(xy)))) @ camera["world_to_camera"]
    return direction / np.linalg.norm(direction, axis=1, keepdims=True)


def triangulate(cameras, west, east):
    a, b = (rays(c, xy) for c, xy in zip(cameras, (west, east)))
    left, right = (np.asarray(c["position_m"]) for c in cameras)
    baseline = right - left
    cosine = np.sum(a * b, axis=1)
    distance = (a @ baseline - cosine * (b @ baseline)) / np.maximum(1 - cosine**2, 1e-10)
    other = cosine * distance - b @ baseline
    xyz = ((left + distance[:, None] * a) + (right + other[:, None] * b)) / 2
    angle = np.degrees(np.arccos(np.clip(abs(cosine), 0., 1.)))
    error = np.maximum.reduce([np.linalg.norm(project(c, xyz) - xy, axis=1)
                               for c, xy in zip(cameras, (west, east))])
    error[(distance <= 0) | (other <= 0)] = np.inf
    return xyz, angle, error


def near_corner(gray, sign):
    """Find the two painted arms terminating at the camera-side doubles corner."""
    g = gray.astype(np.int16)
    # Opposed flanks reject one-sided edges, including broad player shadows.
    mask = np.zeros_like(gray)
    mask[7:-7] = g[7:-7] - np.maximum(g[:-14], g[14:]) > 22
    mask[:len(gray) // 4] = 0
    lines = cv2.HoughLinesP(mask, 1, np.pi / 1080, 100, minLineLength=210, maxLineGap=50)
    if lines is None:
        raise ValueError("no long paint ridges")
    x, y, u, v = lines.reshape(-1, 4).T.astype(float)
    m = (v - y) / np.maximum(u - x, 1)
    b = y - x * m
    # Low oblique 1920 px views. The baseline is shallower than the sideline.
    base = np.flatnonzero((-sign * m > 0.04) & (-sign * m < 0.28))
    side = np.flatnonzero((sign * m > 0.22) & (sign * m < 0.65))
    i, j = np.array(np.meshgrid(base, side)).reshape(2, -1)
    cx = (b[i] - b[j]) / (m[j] - m[i])
    cy = m[i] * cx + b[i]
    near = ((cx > 300) & (cx < 1620) & (cy > 400) & (cy < 980)
            & (abs(cx - (x[i] if sign > 0 else u[i])) < 150)
            & (abs(cx - (u[j] if sign > 0 else x[j])) < 150))
    if not near.any():
        raise ValueError("missing near doubles corner")
    i, j, cx, cy = [k[near] for k in (i, j, cx, cy)]
    hit = cv2.dilate(mask, np.ones((7, 1), np.uint8))

    def supported(ids, dx):
        xx = cx[:, None] + dx
        yy = b[ids, None] + m[ids, None] * xx
        rows = yy.round().astype(int).clip(0, len(gray) - 1)
        cols = xx.round().astype(int).clip(0, gray.shape[1] - 1)
        return hit[rows, cols].mean(axis=1)

    # The singles intersection has paint *past* it along the baseline.
    dx = sign * np.arange(12, 510, 4)
    score = (supported(i, dx) + supported(j, -dx)
             - 0.6 * (supported(i, -dx[:35]) + supported(j, dx[:35])))
    k = score.argmax()
    if score[k] < 1.2:
        raise ValueError("weak doubles corner")
    start = np.array([cx[k], cy[k]])
    lines = []
    for slope, offset in ((m[i[k]], sign * 500), (m[j[k]], -sign * 500)):
        arm = np.array([start, start + offset * np.array([1., slope])])
        pts = line_pixels(gray, arm, 7)
        if len(pts) < 30:
            raise ValueError("insufficient paint near corner")
        lines.append(fit_line(pts))
    return intersection(lines), -lines[0][0] / lines[0][1]


def fit_line(points):
    dx, dy, x, y = cv2.fitLine(points, cv2.DIST_HUBER, 0., 0.01, 0.01).ravel()
    return np.array([dy, -dx, dx * y - dy * x])


def intersection(lines):
    meet = np.cross(*lines)
    if abs(meet[2]) < 0.03:
        raise ValueError("degenerate line crossing")
    return meet[:2] / meet[2]


def nominal_camera(raw, gray):
    height, width = gray.shape
    center = np.array(raw["C"])
    rotation = np.array(raw["R_w2c"])
    focal = np.array([1., height / 1080]) * raw["K"][0][0]
    return dict(position_m=center, world_to_camera=rotation, focal_px=focal,
                principal_px=[width / 2, height / 2], image_size_px=[width, height])


def baseline_corners(center):
    end = "a" if center[0] < 12 else "b"
    side = "high" if center[1] > 5.485 else "low"
    corners = np.array([LANDMARKS[f"baseline_{end}_{line}_{side}"] for line in ("doubles", "singles")])
    return corners, 1 if (end == "a") == (side == "high") else -1


def seed_camera(raw, gray):
    camera = nominal_camera(raw, gray)
    rotation = camera["world_to_camera"]
    corners, sign = baseline_corners(camera["position_m"])
    corner, slope = near_corner(gray, sign)

    def residual(delta):
        pose = dict(camera, world_to_camera=Rotation.from_rotvec(delta).as_matrix() @ rotation)
        outer, inner = project(pose, corners)
        return np.r_[outer - corner, (inner - outer) @ [-slope, 1], 10 * delta]

    change = least_squares(residual, np.zeros(3)).x
    camera["world_to_camera"] = Rotation.from_rotvec(change).as_matrix() @ rotation
    return camera, corner, corners[0]


def check_frames(images, raw, camera):
    """Redetect the doubles corner in each individual window, including non-fit frames."""
    corners, sign = baseline_corners(raw["C"])
    result = {}
    for t, gray in images.items():
        pixel, _ = near_corner(gray, sign)
        nominal = project(nominal_camera(raw, gray), corners[0])
        corrected = project(camera, corners[0])
        error = np.linalg.norm(corrected - pixel)
        if error > 8:
            raise ValueError(f"near corner off by {error:.1f} px at window {t}")
        result[t] = dict(nominal_px=np.linalg.norm(nominal - pixel), fitted_px=error)
    return result


def line_pixels(gray, segment, radius):
    samples, normal, length = _sample_segment(segment, *gray.shape[::-1], step=5)
    if length < 55:
        return np.empty((0, 2))
    strength = _ridge_strength(gray, samples, normal, radius)
    # Reward support along a single straight ridge, even across shadows and occlusions.
    offsets = np.arange(-radius, radius + 1)
    location = np.linspace(-0.5, 0.5, len(samples))
    best = -1
    for slope in np.arange(-min(radius, 0.06 * length), min(radius, 0.06 * length) + 1, 2):
        shift = np.rint(location * slope).astype(int)
        indices = np.arange(len(offsets))[None, :] + shift[:, None]
        values = np.take_along_axis(strength, indices.clip(0, 2 * radius), axis=1)
        values[(indices < 0) | (indices > 2 * radius)] = 0
        score = (np.clip(values, 0, 65).mean(axis=0) - 0.15 * abs(offsets))
        if score.max() > best:
            best = score.max()
            expected = offsets[score.argmax()] + shift
    match = np.where(abs(offsets[None, :] - expected[:, None]) <= 3, strength, 0)
    keep = match.max(axis=1) > 14
    weight = np.maximum(match[keep] - 10, 0)
    peaks = (weight @ offsets) / weight.sum(axis=1)
    return samples[keep] + peaks[:, None] * normal


def line_equations(segments):
    homogeneous = np.concatenate([segments, np.ones((*segments.shape[:-1], 1))], axis=-1)
    lines = np.cross(homogeneous[:, 0], homogeneous[:, 1])
    return lines / np.linalg.norm(lines[:, :2], axis=1, keepdims=True)


def refine(gray, seed, crossing, *, segments=SEGMENTS, exclude=None):
    def adjusted(params):
        return dict(seed, world_to_camera=Rotation.from_rotvec(params[:3]).as_matrix() @ seed["world_to_camera"],
                    position_m=seed["position_m"] + params[3:6],
                    focal_px=seed["focal_px"] * (1 + params[6]))

    def residual(params):
        lines = line_equations(project(adjusted(params), segments))
        distance = np.sum(lines[labels, :2] * pixels, axis=1) + lines[labels, 2]
        prior = params / [0.01, 0.01, 0.01, 0.07, 0.07, 0.03, 0.01]
        return np.r_[distance, np.tile(prior, 16)]

    params = np.zeros(7)
    if exclude is None:
        exclude = {"baseline_b" if seed["position_m"][0] < 12 else "baseline_a"}
    for radius in [18, 10, 6, 4]:
        camera = adjusted(params)
        reserved = project(camera, crossing)
        data = []
        projected = project(camera, segments)
        for i, name in enumerate(LINES):
            # The net tape can outscore the far baseline in a low corner view.
            if name in exclude:
                continue
            points = line_pixels(gray, projected[i], radius)
            points = points[np.linalg.norm(points - reserved, axis=1) > 110]
            if len(points) >= 10:
                data.extend((i, point) for point in points)
        if len(data) < 90:
            raise ValueError("insufficient visible paint")
        labels, pixels = map(np.asarray, zip(*data))
        params = least_squares(residual, params, loss="soft_l1", f_scale=1.5).x
    return adjusted(params), float(np.median(abs(residual(params)[:len(pixels)])))


def observe_crossing(gray, camera, key, *, segments=SEGMENTS, arms=None):
    center = project(camera, np.array(LANDMARKS[key]))
    measured = []
    for name, segment in zip(LINES, project(camera, segments)):
        if name not in (arms or (key.removesuffix("_center"), "center_service")):
            continue
        points = line_pixels(gray, segment, 8)
        distance = np.linalg.norm(points - center, axis=1)
        near = points[(distance > 8) & (distance < 105)]
        if len(near) < 6:
            return None
        measured.append(fit_line(near))
    return intersection(measured)


def half_turn_camera(camera):
    """Rotate world coordinates around the center of the court. Pixels stay fixed."""
    signs = np.array([-1., -1., 1.])
    return dict(camera, position_m=np.array([LENGTH, DOUBLES_WIDTH, 0.]) + signs * camera["position_m"],
                world_to_camera=signs * camera["world_to_camera"])


def sideline_calibration(images, raw, name):
    """Net-side cameras face a single baseline. Reserve the service T for stereo QA."""
    gray = np.median(list(images.values()), axis=0).astype(np.uint8)
    seed = nominal_camera(raw, gray)
    turned = seed["world_to_camera"][2, 0] > 0
    if turned:
        seed = half_turn_camera(seed)
    # The opposite half is behind these cameras. Exclude those two lines and
    # shorten the longitudinal ridges at the net before perspective projection.
    key = "service_a_center"
    camera, error = refine(gray, seed, np.array(LANDMARKS[key]), segments=HALF_SEGMENTS,
                           exclude=HIDDEN_LINES)
    crossing = observe_crossing(gray, camera, key, segments=HALF_SEGMENTS)
    if (error > 2 or crossing is None or
            np.linalg.norm(crossing - project(camera, np.array(LANDMARKS[key]))) > 10):
        raise ValueError(f"failed service T check for {name}")
    near = "high" if camera["position_m"][1] > DOUBLES_WIDTH / 2 else "low"
    # A tight crop can exclude the doubles corner. Select the visible baseline
    # intersection by geometry, before testing it against the paint.
    outer = np.array(LANDMARKS[f"baseline_a_doubles_{near}"])
    x, y = project(camera, outer)
    visible = 0 <= x < gray.shape[1] and 0 <= y < gray.shape[0]
    side = f"doubles_{near}" if visible else f"singles_{near}"
    corner = f"baseline_a_{side}"
    xyz = np.array(LANDMARKS[corner])
    checks = {}
    for t, frame in images.items():
        point = observe_crossing(frame, camera, corner, segments=HALF_SEGMENTS, arms=("baseline_a", side))
        if point is None or np.linalg.norm(point - project(camera, xyz)) > 8:
            raise ValueError(f"failed baseline crossing check for {name} at {t}")
        checks[t] = dict(nominal_px=np.linalg.norm(point - project(seed, xyz)),
                         fitted_px=np.linalg.norm(point - project(camera, xyz)),
                         baseline_line="doubles" if visible else "singles")
    if turned:
        camera = half_turn_camera(camera)
    return camera, error, crossing, checks


def calibration(images, raw, name):
    side = "b" if raw["C"][0] > 12 else "a"
    key = f"service_{side}_center"
    gray = np.median(images, axis=0).astype(np.uint8)
    seed, corner, landmark = seed_camera(raw, gray)
    camera, fit_error = refine(gray, seed, np.array(LANDMARKS[key]))
    corner_error = np.linalg.norm(project(camera, landmark) - corner)
    observed = observe_crossing(gray, camera, key)
    if (fit_error > 2 or corner_error > 8 or observed is None
            or np.linalg.norm(project(camera, np.array(LANDMARKS[key])) - observed) > 10):
        raise ValueError(f"could not validate court paint for {name}")
    return camera, fit_error, observed, corner_error


def background_features(gray):
    keypoints, descriptors = cv2.SIFT_create(nfeatures=2300).detectAndCompute(
        cv2.resize(gray, None, fx=0.5, fy=0.5), None)
    return np.array([point.pt for point in keypoints]) * 2, descriptors


def camera_shift(reference, current):
    xy, initial = reference
    uv, final = current
    matches = cv2.BFMatcher().knnMatch(initial, final, k=2)
    pairs = [(a.queryIdx, a.trainIdx) for a, b in matches if a.distance < 0.72 * b.distance]
    if len(pairs) < 30:
        raise ValueError("too few background correspondences")
    u, v = np.array(pairs).T
    # Check for pan, roll or zoom. A full projective fit is poorly constrained
    # when almost all texture comes from the distant fence above the court.
    transform, mask = cv2.estimateAffinePartial2D(xy[u], uv[v], ransacReprojThreshold=3.)
    if transform is None or mask.sum() < 30:
        raise ValueError("unstable background")
    probes = np.array([[200., 400.], [960., 550.], [1750., 620.], [960., 790.]])
    moved = cv2.transform(probes[None], transform)[0]
    return float(np.linalg.norm(moved - probes, axis=1).max())
