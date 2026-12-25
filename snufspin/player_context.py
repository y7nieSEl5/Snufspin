"""Position coverage and optional ball-relative cues from a cached player track."""

from bisect import bisect_left, bisect_right
import math
from statistics import median

from .court import DOUBLES_WIDTH, LENGTH, SERVICE_DISTANCE
from .identity import identity_frames
from .players import SIDES, report_slot_counts


def _grounded(p):
    return p["visible"] and not p["edge_clipped"] and p["position_source"] == "ankles"


def _wrist(p, joint):
    if p["visible"]:
        x, y, confidence = p["keypoints"][joint]
        if confidence >= .5:
            return x, y
    return None


def _height(p, camera=None):
    """Full-body scale in pixels, shared by both proximity and motion."""
    _, top, _, bottom = p["box_xyxy_px"]
    box = bottom - top
    if not p["edge_clipped"]:
        return box

    # A cropped box bottom can give the wrong depth. Prefer an observed
    # torso in that case, and project directly when ankle or hip depth is available.
    joints = [p["keypoints"][i] for i in (5, 6, 11, 12)]
    torso = None
    if all(c >= .5 for _, _, c in joints):
        shoulders = [(a + b) / 2 for a, b in zip(joints[0][:2], joints[1][:2])]
        hips = [(a + b) / 2 for a, b in zip(joints[2][:2], joints[3][:2])]
        torso = 3 * math.dist(shoulders, hips)
    if camera is not None and (p["position_source"] in ("ankles", "hips") or not torso):
        points = [[p["x_m"], p["y_m"], z] for z in (0., 1.75)]
        if min(camera.depth(points)) > 0:
            foot, head = camera.project(points)
            return max(box, math.dist(foot, head))
    return max(box, torso or 0.)


def _runs(times, track, usable):
    """Contiguous usable ranges, split at misses and large timestamp gaps."""
    start = None
    for i, p in enumerate(track):
        valid = usable(p)
        if start is not None and (not valid or times[i] - times[i - 1] > .15):
            yield start, i
            start = None
        if start is None and valid:
            start = i
    if start is not None:
        yield start, len(track)


def _foot_speeds(times, track):
    # Compare two short medians, not successive noisy ankle projections.
    speed = [None] * len(track)
    for first, stop in _runs(times, track, _grounded):
        def midpoint(a, b):
            return [median(p[key] for p in track[a:b]) for key in ("x_m", "y_m")]

        for i in range(first, stop):
            left = bisect_left(times, times[i] - .30, first, i)
            right = bisect_right(times, times[i] + .30, i, stop)
            if times[right - 1] - times[left] < .25:
                continue
            a = bisect_right(times, times[left] + .10, left, right)
            b = bisect_left(times, times[right - 1] - .10, a, right)
            dt = median(times[b:right]) - median(times[left:a])
            speed[i] = math.dist(midpoint(left, a), midpoint(b, right)) / dt
    return speed


def _wrist_peaks(times, track, heights=None):
    if heights is None:
        heights = [_height(p) if p["visible"] else None for p in track]
    peaks = [None] * len(track)
    for joint in (9, 10):
        for first, stop in _runs(times, track, lambda p: _wrist(p, joint) is not None):
            for i in range(first, stop):
                j = bisect_left(times, times[i] + .035, i + 1, stop)
                if j == stop or times[j] - times[i] > .10:
                    continue
                span = times[j] - times[i]
                size = (heights[i] + heights[j]) * .5
                speed = math.dist(_wrist(track[i], joint), _wrist(track[j], joint)) / (size * span)
                # Both endpoints must lie inside the same +/-80ms contact window.
                lo = bisect_left(times, times[j] - .08, first, stop)
                hi = bisect_right(times, times[i] + .08, lo, stop)
                for k in range(lo, hi):
                    peaks[k] = max(peaks[k] or 0., speed)
    return peaks


def _summary(times, track, speed):
    zones = {"net_to_service": 0., "service_to_baseline": 0., "behind_baseline": 0.}
    seconds = 0.
    for i, (p, q) in enumerate(zip(track, track[1:])):
        dt = times[i + 1] - times[i]
        if dt > .15 or not (_grounded(p) and _grounded(q)):
            continue
        seconds += dt
        depth = abs((p["x_m"] + q["x_m"]) / 2 - LENGTH / 2)
        zone = ("net_to_service" if depth <= SERVICE_DISTANCE else
                "service_to_baseline" if depth <= LENGTH / 2 else "behind_baseline")
        zones[zone] += dt
    valid = [s for s in speed if s is not None]
    return dict(track_id=track[0]["track_id"], visible_frames=sum(p["visible"] for p in track),
                clipped_frames=sum(p["edge_clipped"] for p in track),
                usable_position_frames=sum(map(_grounded, track)), observed_s=seconds,
                zone_seconds=zones, median_speed_m_s=median(valid) if valid else None)


def _features(p, point, speed, peak, height):
    row = dict(track_id=p["track_id"], visible=p["visible"], edge_clipped=p["edge_clipped"],
               wrist_proximity=None, box_proximity=None, wrist_peak_heights_s=peak,
               foot_speed_m_s=speed, x_normalized=None, y_normalized=None)
    if p.get("identity_uncertain"):
        row.update(track_id=None, identity_uncertain=True)
    if not p["visible"]:
        return row
    if _grounded(p):
        row.update(x_normalized=p["x_m"] / LENGTH, y_normalized=p["y_m"] / DOUBLES_WIDTH)
    x, y = point.x_px, point.y_px
    l, t, r, b = p["box_xyxy_px"]
    distance = math.hypot(max(l - x, 0, x - r), max(t - y, 0, y - b))
    row["box_proximity"] = math.exp(-2 * distance / height)
    wrists = [w for j in (9, 10) if (w := _wrist(p, j)) is not None]
    if wrists:
        closest = min(math.dist((x, y), w) for w in wrists)
        row["wrist_proximity"] = math.exp(-2 * closest / height)
    return row


_MATCH_FIELDS = ("wrist_proximity", "box_proximity", "wrist_peak_heights_s",
                 "foot_speed_m_s", "x_normalized", "y_normalized")


def _pool_side(slots):
    """Keep a single coherent player and an independent side-wide swing cue."""
    visible = [p for p in slots if p["visible"]]

    def rank(p):
        # Prefer measured wrists, then box proximity. Resolve exact ties by
        # remaining features, never by slot index, ID or detector order.
        return tuple(-1. if p[k] is None else p[k] for k in _MATCH_FIELDS)

    best = max(visible, key=rank, default=None)
    peaks = [p["wrist_peak_heights_s"] for p in visible if p["wrist_peak_heights_s"] is not None]
    return dict(any_visible=bool(visible), any_clipped=any(p["edge_clipped"] for p in visible),
                **{k: best[k] if best is not None else None for k in _MATCH_FIELDS},
                max_wrist_peak_heights_s=max(peaks, default=None))


def _rally_camera(camera, report):
    # Ball pixels use the original grid. Only advertise a compatible Rust
    # pinhole camera if those pixels are already undistorted.
    if camera is None or (camera.intrinsics.distortion is not None and camera.intrinsics.distortion.any()):
        return None
    k = camera.intrinsics.K
    return dict(position_m=camera.center.tolist(), world_to_camera=camera.R.tolist(),
                focal_px=[float(k[0, 0]), float(k[1, 1])], principal_px=k[:2, 2].tolist(),
                image_size_px=[report["width"], report["height"]])


def player_context(report, camera, points=(), *, rally_id=None):
    """Keep each measured ball token, including those with zero visible players."""
    times = report["timestamps_s"]
    measured = sorted((p for p in points if p.provenance == "measured"), key=lambda p: p.frame)
    result = {k: report[k] for k in ("video_sha256", "calibration_sha256", "mode", "camera_end")}
    result.update(schema_version=2, id=rally_id or report["video_sha256"],
                  camera=_rally_camera(camera, report), span_s=times[-1] - times[0], tracks=[], samples=[])
    for point in measured:
        x, y = point.x_px, point.y_px
        w, h = report["width"], report["height"]
        border = min(x / w, y / h, (w - x) / w, (h - y) / h)
        elevation = None if camera is None else math.asin(camera.pixel_ray([x, y])[1][2])
        result["samples"].append(dict(frame=point.frame, time_s=times[point.frame], pixel=[x, y],
                                      ray_elevation_rad=elevation, ball_near_border=border <= .05,
                                      near=[], far=[]))
    frames = identity_frames(times, report["frames"])
    counts = report_slot_counts(report)
    for s in SIDES:
        for index in range(counts[s]):
            track = [f[s][index] for f in frames]
            track = [dict(p, visible=False, edge_clipped=False) if p.get("identity_uncertain")
                     else p for p in track]
            speed = _foot_speeds(times, track)
            result["tracks"].append(_summary(times, track, speed))
            if measured:
                heights = [_height(p, camera) if p["visible"] else None for p in track]
                peaks = _wrist_peaks(times, track, heights)
                for point, sample in zip(measured, result["samples"]):
                    i = point.frame
                    sample[s].append(_features(track[i], point, speed[i], peaks[i], heights[i]))
    for sample in result["samples"]:
        sample["players"] = {s: _pool_side(sample[s]) for s in SIDES}
    return result
