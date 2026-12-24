"""Confirm point-opening contact hypotheses using pose and calibrated flight."""
from bisect import bisect_left

import numpy as np

from .court import LENGTH
from .shot_classification import pose_evidence


def proposals(hits, scores, nets):
    """Only test quiet starts and resets after a net, never interior weak peaks."""
    live = dict(scores.get("hit_live", []))
    peaks = sorted(scores.get("hit_peaks", []))
    for j, (t, score) in enumerate(peaks):
        i = bisect_left(hits, t)
        previous = hits[i-1] if i else None
        if previous is not None and t-previous <= 3.5 and not any(previous+.08 <= n < t for n in nets):
            continue
        if i < len(hits) and hits[i] == t:
            if score < .86:
                continue
            # A later weak local maximum supplies the departure time. A toss
            # apex alone is usually earlier than racket contact.
            stop = hits[i+1] if i+1 < len(hits) else float("inf")
            for k in range(j+1, len(peaks)):
                u, p = peaks[k]
                if u-t > 1.8+1e-8 or u+.25 >= stop:
                    break
                if (.7-1e-8 <= u-t and p < .86
                        and not any(t < n <= u for n in nets)):
                    yield u, dict(toss_s=t, peak=p)
        elif .65 <= score < .86 and live.get(t, 0) >= .9:
            if i == len(hits) or hits[i]-t > .25:
                yield t, dict(peak=score, live=live[t])


def toss(camera, observations, start, contact, baseline):
    """Approximate the toss in the vertical plane through the server."""
    points = [p for p in observations if start <= p["time_s"] <= contact]
    if len(points) < 8:
        return False
    t = np.array([p["time_s"]-start for p in points])
    uv = np.array([p["pixel"] for p in points])
    xy = (uv-camera["principal_px"])/camera["focal_px"]
    rays = np.column_stack((xy, np.ones(len(t)))) @ camera["world_to_camera"]
    origin = np.array(camera["position_m"])
    if np.any(abs(rays[:, 0]) < .1):
        return False
    depth = (baseline-origin[0])/rays[:, 0]
    xyz = origin + depth[:, None]*rays
    # Require a supported rise followed by an actual turn. Ignore isolated
    # detections well off the toss parabola.
    keep = (depth > 0) & (xyz[:, 2] > .2) & (xyz[:, 2] < 7)
    for _ in range(2):
        if keep.sum() < 8 or np.ptp(t[keep]) < .42:
            return False
        a, b, c = np.polyfit(t[keep], xyz[keep, 2], 2)
        keep &= abs(np.polyval([a, b, c], t)-xyz[:, 2]) < .22
    if keep.sum() < 8 or not -9 < a < -2:
        return False
    apex = -b/(2*a)
    height = np.polyval([a, b, c], apex)
    return bool(t[keep].min() <= .25 and contact-start-t[keep].max() <= .15
                and t[keep].min()+.25 <= apex <= t[keep].max()-.035
                and (contact-start)-apex <= .55 and height >= 2.4
                and 0 < b*3.6 < 35 and np.ptp(xyz[keep, 1]) < 2.)


def confirmed(event, inputs, fit, window):
    side = event.get("pose_side")
    if not side or side not in event["opening_check"].get("toss_sides", ("near", "far")):
        return False
    # Distant ankles can project well behind the baseline. Keep the
    # in-court limit tight so midcourt overheads cannot open a point.
    lo, hi = (-2.2, 2.2) if side == "near" else (LENGTH-2.2, LENGTH+4.)
    if not any(p.get("overhead") and p.get("x_m") is not None and lo <= p["x_m"] <= hi
               for p in (pose_evidence(window, side, hand, inputs) for hand in ("right", "left"))):
        return False
    if event.get("net_terminated"):
        return .08 <= event["duration_s"] <= 1.10 + 1e-9
    samples = fit.get("samples", [])
    sign = 1 if side == "near" else -1
    return bool(len(samples) >= 6 and fit.get("speed_kmh", 0) >= 50
                and samples[0]["time_s"] <= .14 and samples[0]["position_m"][2] >= 2.1
                and sign*(samples[0]["position_m"][0]-LENGTH/2) < 0
                and any(sign*(s["position_m"][0]-LENGTH/2) > 0 for s in samples))
