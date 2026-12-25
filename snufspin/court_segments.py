"""Calibrate a pinhole camera from matched court line segments."""

from itertools import combinations, islice

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

from . import court_polish
from .calibration import Calibration, Camera, CourtMapping
from .court import LINES
from .court_fit import CORNERS, _physical_court
from .court_paint import bidirectional_paint, score_mapping
from .line_court import _CROSS, _PAINT, _line_hypotheses, _prepare_segments, _rectangles, _segment_scores

VP_TOLERANCE = np.sin(np.deg2rad(4))
VP_PARTITIONS = 12
TEMPLATE_NAMES = tuple(LINES)
ACROSS = np.array([name in _CROSS for name in TEMPLATE_NAMES])
TEMPLATE_XYZ = np.concatenate((_PAINT, np.zeros((*_PAINT.shape[:2], 1))), axis=-1)
COURT_CORNERS = np.column_stack((CORNERS, np.zeros(len(CORNERS))))


def horizontal_vps(equations, K, up):
    """Back-project each image line to a plane, then intersect it with the ground direction plane."""
    normals = equations @ K
    directions = np.cross(normals, up)
    norms = np.linalg.norm(directions, axis=1)
    valid = norms > 1e-8 * np.linalg.norm(normals, axis=1)
    directions = directions[valid] / norms[valid, None]
    # Keep homogeneous coordinates so directions at infinity remain valid.
    return np.stack((directions, np.cross(up, directions)), axis=1) @ K.T


def vp_partitions(segments, lengths, equations, K, up):
    """Vote for paired court directions using gravity when available."""
    if len(segments) < 4:
        return
    if up is not None:
        # Allow some error in the estimated horizon at proposal time.
        tolerance = np.sin(np.deg2rad(6))
        points = horizontal_vps(equations, K, up).reshape(-1, 3)
        hypotheses = zip(range(0, len(points), 2), range(1, len(points), 2))
    else:
        # Supplied intrinsics alone do not determine the horizon.
        tolerance = VP_TOLERANCE
        pairs = np.array(list(combinations(range(min(len(segments), 18)), 2)))
        points = np.cross(equations[pairs[:, 0]], equations[pairs[:, 1]])
        points = points[np.linalg.norm(points, axis=1) > 1e-9]
        hypotheses = combinations(range(len(points)), 2)
    # Center and scale the projective coordinates before measuring angular errors.
    center = segments.mean(axis=(0, 1))
    scale = np.ptp(segments.reshape(-1, 2), axis=0).max()
    if scale <= 0:
        return
    points[:, :2] = (points[:, :2] - points[:, 2:] * center) / scale
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    midpoints = (segments.mean(axis=1) - center) / scale
    vectors = points[:, None, :2] - points[:, None, 2:] * midpoints
    sine_error = np.abs(np.einsum("pnd,nd->pn", vectors, equations[:, :2]))
    magnitude = np.linalg.norm(vectors, axis=2)
    sine_error = np.divide(sine_error, magnitude, out=np.ones_like(sine_error), where=magnitude > 1e-9)

    partitions = {}
    indexes = np.arange(len(segments))
    for a, b in hypotheses:
        first = sine_error[a] <= sine_error[b]
        best_error = np.minimum(sine_error[a], sine_error[b])
        included = best_error <= tolerance
        groups = (tuple(indexes[first & included][:24]), tuple(indexes[~first & included][:24]))
        if min(map(len, groups)) < 2:
            continue
        # Require that each assigned pencil has support distinct from the other pencil.
        difference = np.abs(sine_error[a] - sine_error[b])
        if min(np.count_nonzero(difference[list(group)] >= tolerance / 2) for group in groups) < 2:
            continue
        score = float(np.sum(np.sqrt(lengths) * np.maximum(0, 1 - best_error / tolerance)))
        key = tuple(sorted(groups))
        previous = partitions.get(key)
        if previous is None or score > previous[0]:
            vps = points[[a, b]].copy()
            vps[:, :2] = vps[:, :2] * scale + vps[:, 2:] * center
            partitions[key] = score, groups, vps

    for _, groups, vps in sorted(partitions.values(), key=lambda x: -x[0])[:VP_PARTITIONS]:
        yield np.array(groups[0]), np.array(groups[1]), vps
        yield np.array(groups[1]), np.array(groups[0]), vps[::-1]


def direct_mapping(matches, equations, width, height):
    """Fit H from endpoint-on-supporting-line constraints in normalized coordinates."""
    model_ids = list(matches)
    across = sum(list(LINES)[i] in _CROSS for i in model_ids)
    if min(across, len(matches) - across) < 2:
        return None

    image_normalizer = np.array([[1 / width, 0, -0.5], [0, 1 / width, -height / (2 * width)], [0, 0, 1]])
    court_scale = np.ptp(_PAINT[:, :, 0])
    center = (_PAINT.max(axis=(0, 1)) + _PAINT.min(axis=(0, 1))) / 2
    court_normalizer = np.eye(3)
    court_normalizer[:2, :2] /= court_scale
    court_normalizer[:2, 2] = -center / court_scale
    image_to_pixels = np.linalg.inv(image_normalizer)
    lines = equations[list(matches.values())] @ image_to_pixels
    lines /= np.linalg.norm(lines[:, :2], axis=1, keepdims=True)
    model = np.concatenate((_PAINT[model_ids], np.ones((len(matches), 2, 1))), axis=-1)
    model = model @ court_normalizer.T
    constraints = np.einsum("ni,nkj->nkij", lines, model).reshape(-1, 9)
    _, singular_values, basis = np.linalg.svd(constraints)
    if singular_values[7] < 1e-8 * singular_values[0]:
        return None
    H = image_to_pixels @ basis[-1].reshape(3, 3) @ court_normalizer
    if np.linalg.matrix_rank(H) != 3:
        return None
    mapping = CourtMapping(H)
    return mapping if _physical_court(mapping) else None


def pose_parameters(mapping, intrinsics):
    """Initialize a Euclidean pose from the direct segment homography."""
    normalized = np.linalg.solve(intrinsics.K, mapping.H)
    scale = 2 / (np.linalg.norm(normalized[:, 0]) + np.linalg.norm(normalized[:, 1]))
    scale *= np.sign(normalized[2, 2])
    a, b, t = (scale * normalized).T
    u, _, vh = np.linalg.svd(np.column_stack((a, b, np.cross(a, b))))
    rotation = u @ vh
    return np.r_[cv2.Rodrigues(rotation)[0].ravel(), t]


def segment_residuals(params, intrinsics, model, observed):
    rotation = cv2.Rodrigues(params[:3])[0]
    # Form the projected supporting line from homogeneous endpoints. No detected
    # intersections or correspondence between observed and template endpoints is needed.
    projected = (model @ rotation.T + params[3:]) @ intrinsics.K.T
    lines = np.cross(projected[:, 0], projected[:, 1])
    normals = np.maximum(np.linalg.norm(lines[:, :2], axis=1, keepdims=True), 1e-12)
    lines /= normals
    return (np.einsum("nei,ni->ne", observed, lines[:, :2]) + lines[:, 2:]).ravel()


def segment_support(mapping, prepared, width):
    """Independently rematch length-filtered segments to the scored pose's court."""
    segments, _, equations, _, _ = prepared
    if not len(segments):
        return {"score": 0.0, "along": 0, "across": 0}
    projected = mapping.project(_PAINT)
    scores = _segment_scores(projected[None], segments, max(4.0, width / 120))[0]
    # A lengthwise segment must point towards H[:,0], a transverse segment
    # towards H[:,1]. Homogeneous coordinates also handle a VP at infinity.
    vps = mapping.H[:, :2].T
    vectors = vps[:, None, :2] - vps[:, None, 2:] * segments.mean(axis=1)
    sine = abs(np.einsum("vsi,si->vs", vectors, equations[:, :2]))
    agrees = sine <= VP_TOLERANCE * np.linalg.norm(vectors, axis=-1)
    scores *= agrees[ACROSS.astype(int)]
    lines, observations = linear_sum_assignment(scores, maximize=True)
    weights = scores[lines, observations]
    supported = lines[weights >= .35]
    return {
        "score": float(weights.sum()),
        "along": int(np.count_nonzero(~ACROSS[supported])),
        "across": int(np.count_nonzero(ACROSS[supported])),
    }


def fit_segment_pose(mapping, matched_segments, intrinsics):
    """Fit metric rotation and translation while keeping intrinsics fixed."""
    model = TEMPLATE_XYZ[[TEMPLATE_NAMES.index(name) for name in matched_segments]]
    observed = np.array(list(matched_segments.values()))
    start = pose_parameters(mapping, intrinsics)

    def objective(params):
        return segment_residuals(params, intrinsics, model, observed)

    fit = least_squares(objective, start, loss="soft_l1", f_scale=3.0, max_nfev=250)
    if not fit.success or np.linalg.matrix_rank(fit.jac) < 6:
        return None, {"status": "pose_fit_failed"}
    camera = Camera(intrinsics, cv2.Rodrigues(fit.x[:3])[0], fit.x[3:])
    if camera.center[2] <= 0 or np.any(camera.depth(COURT_CORNERS) <= 0):
        return None, {"status": "nonphysical_pose"}

    return camera, {
        "status": "fitted",
        "endpoint_line_p90_px": float(np.quantile(abs(objective(fit.x)), .90)),
    }


def score_segment_pose(mapping, prepared, gray, width):
    """Score the unchanged pose across the clip and test two-direction support."""
    segment_scores = {index: segment_support(mapping, lines, width) for index, lines in prepared.items()}
    paint = score_mapping(mapping, gray)
    supported = sum(
        paint.frames[index]["supported"] and min(row["along"], row["across"]) >= 2
        for index, row in segment_scores.items()
    )
    return {
        "segment_support": segment_scores,
        "median_segment_score": float(np.median([row["score"] for row in segment_scores.values()])),
        "paint_score": paint.score,
        "paint_support": paint.frames,
        "paint_frames": sum(row["supported"] for row in paint.frames.values()),
        "joint_support_frames": supported,
        "eligible": supported >= max(2, len(gray) // 2 + 1),
    }


def score_refinement(camera, intrinsics, up, median, entry, *, independent=False):
    """Use the median for ranking and verification, never as an extra frame vote."""
    background = score_mapping(CourtMapping.from_camera(camera), {0: median}).frames[0]
    paint = entry["paint_support"]
    votes = sum(bidirectional_paint(frame) for frame in paint.values())
    # A quarter-turn can match a service box and nearby clutter and still
    # agree with gravity. Require both end lines for purely image-derived seeds.
    verified = bidirectional_paint(background, both_baselines=independent)
    physical = (.5 <= camera.center[2] <= 25 and np.all(camera.depth(COURT_CORNERS) > 0)
                and abs(np.log(camera.intrinsics.K[0, 0] / intrinsics.K[0, 0])) <= .25)
    if physical:
        corners = camera.project(COURT_CORNERS[[0, 1, 3, 2]]).astype(np.float32)
        physical = cv2.isContourConvex(corners)
    entry["physical_pose"] = bool(physical)
    if up is not None:
        tilt = float(np.degrees(np.arccos(np.clip(camera.R[:, 2] @ up, -1, 1))))
        entry["gravity_error_deg"] = tilt
        corroborated = tilt <= 7
    else:
        # Supplied intrinsics provide no independent measurement of gravity.
        corroborated = entry["eligible"]
    entry.update(median_paint=background, bidirectional_frames=votes,
                 combined_paint_score=entry["paint_score"] + background["score"],
                 eligible=bool(physical and corroborated and verified and votes >= max(2, len(paint) // 2 + 1)))


def pose_rank(candidate):
    return not candidate["eligible"], -candidate["combined_paint_score"], -candidate["median_segment_score"]


def wide_hypotheses(prepared, width, height, K, up):
    segments, lengths, equations, _, _ = prepared
    seen = set()

    def rectangles():
        for along, across, _ in vp_partitions(segments, lengths, equations, K, up):
            # Bound the work per partition, including both assignments of the axes.
            yield from islice(_rectangles(along, across, equations, segments, width, height, seen), 256)

    return _line_hypotheses(segments, equations, None, None, width, height, 12, rects=rectangles())


def fit_court_segments(frames, refined_segments, source, intrinsics, *, background):
    """Select a shared pose in the rectified image grid from blind segment matches."""
    if len(frames) < 2 or frames.keys() != refined_segments.keys():
        raise ValueError("the segment solver needs matching segments on at least two sampled frames")
    if intrinsics.distortion is not None and np.any(intrinsics.distortion):
        raise ValueError("the segment solver needs pinhole intrinsics with zero distortion")
    height, width = next(iter(frames.values())).shape[:2]
    gray = {index: cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for index, frame in frames.items()}
    prepared = {
        index: _prepare_segments(segments, width, height, .03)
        for index, segments in refined_segments.items()
    }
    diagnostics = {"frames": {}}
    ranked = []
    proposals = dict(prepared)
    image, fragments = background
    median = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    paint = court_polish.median_paint_segments(image)
    pooled = court_polish.pool_segments(fragments, paint)
    proposals["median"] = _prepare_segments(pooled, width, height, .03)
    # Reserve a separate shortlist so clutter cannot crowd paint-only
    # rectangles out of the pooled top twelve. Both compete on every clip.
    if len(paint) >= 4 and len(fragments):
        proposals["median_paint"] = _prepare_segments(paint, width, height, .03)
    # Prepared segments retain their endpoints through length sorting and filtering.
    median_lines = proposals["median"][0]
    learned = np.all(median_lines[:, None] == fragments[None], axis=(2, 3)).any(axis=1)
    diagnostics["median_segments"] = dict(letr=len(fragments), paint=len(paint), pooled=len(pooled))

    def evaluate(index, camera, entry, seed_score=None):
        mapping = CourtMapping.from_camera(camera)
        entry.update(score_segment_pose(mapping, prepared, gray, width))
        entry["camera_center_m"] = camera.center.tolist()
        entry["focal_px"] = float(camera.intrinsics.K[0, 0])
        score_refinement(camera, intrinsics, source.get("camera_up"), median, entry,
                         independent=entry.get("paint_only", False))
        if seed_score is not None:
            entry["seed_paint_score"] = seed_score
            if entry["combined_paint_score"] <= seed_score:
                return
        ranked.append((index, camera, mapping, entry))

    def consider(index, camera, entry):
        evaluate(index, camera, entry)
        candidate, info = court_polish.polish(camera, median, up=source.get("camera_up"))
        if info["passes"]:
            refined = {**entry, "polish": info}
            refined["seed_endpoint_line_p90_px"] = refined.pop("endpoint_line_p90_px")
            evaluate(index, candidate, refined, entry["combined_paint_score"])

    def search(index, lines):
        entry = diagnostics["frames"][str(index)] = {}
        candidates = wide_hypotheses(lines, width, height, intrinsics.K, source.get("camera_up"))
        if not candidates:
            entry["status"] = "no_vanishing_direction_hypothesis"
            return
        first = len(ranked)
        seen = set()
        for rank, (_, _, matches, _) in enumerate(candidates, 1):
            key = tuple(sorted(matches.items()))
            if key in seen:
                continue
            seen.add(key)
            seed = direct_mapping(matches, lines[2], width, height)
            if seed is None:
                entry["status"] = "no_direct_segment_homography"
                continue
            matched = {TEMPLATE_NAMES[m]: lines[0][i] for m, i in matches.items()}
            camera, fit = fit_segment_pose(seed, matched, intrinsics)
            if camera is None:
                entry.update(fit)
                continue
            if index in ("median", "median_paint"):
                fit["paint_only"] = index == "median_paint" or not any(learned[i] for i in matches.values())
            fit.update(rank=rank, matched_segments={name: segment.tolist() for name, segment in matched.items()})
            consider(index, camera, fit)
        if len(ranked) > first:
            entry.update(min(ranked[first:], key=lambda item: pose_rank(item[3]))[3])
        entry["distinct_matches"] = len(seen)

    for index, lines in proposals.items():
        search(index, lines)

    if not ranked:
        diagnostics["status"] = "no_segment_pose"
        return None, diagnostics
    index, camera, mapping, top = min(ranked, key=lambda item: pose_rank(item[3]))
    diagnostics["top_frame"] = index
    if not top["eligible"]:
        diagnostics["status"] = "segment_pose_support_failed"
        return None, diagnostics
    diagnostics.update(status="camera", pose_status="accepted", winning_frame=index)
    return Calibration(mapping, {**source, "pose_method": "vp_segments_refined"}, camera), diagnostics
