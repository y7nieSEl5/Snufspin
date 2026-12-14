"""Optional soft evidence from player arm motion around ball proposals."""

import numpy as np


def speed(a, b, dt):
    if not (a["visible"] and b["visible"] and a["track_id"] == b["track_id"]):
        return
    h = np.mean([p["box_xyxy_px"][3] - p["box_xyxy_px"][1] for p in (a, b)])
    x, y = (np.array(p["keypoints"]) for p in (a, b))
    visible = np.minimum(x[:, 2], y[:, 2]) >= 0.4
    torso = [i for i in (5, 6, 11, 12) if visible[i]]
    if len(torso) < 2 or h < 25:
        return
    vel = (y[:, :2] - x[:, :2]) / (h * dt)
    arm = [i for i in (7, 8, 9, 10) if visible[i]]
    if not arm:
        return
    return np.linalg.norm(vel[arm] - np.median(vel[torso], axis=0), axis=1).max()


def swings(report, track):
    if report["video_sha256"] != track["video_sha256"]:
        raise ValueError("Wrong pose source")
    timestamps = report["timestamps_s"]
    frames = report["frames"]
    # Player slots are fixed to the court, not camera-relative.
    if (
        len(timestamps) != len(frames)
        or not np.all(np.isfinite(timestamps))
        or np.any(np.diff(timestamps) <= 0)
    ):
        raise ValueError("Invalid pose clock")
    sides = ["near", "far"] if track["camera"]["position_m"][0] < 0 else ["far", "near"]
    rows = []
    for i in range(1, len(frames)):
        a, b = timestamps[i - 1 : i + 1]
        if 0.06 < b - a < 0.15:
            s = []
            for key in sides:
                vals = [
                    z
                    for p, q in zip(frames[i - 1][key], frames[i][key], strict=True)
                    if (z := speed(p, q, b - a)) is not None
                ]
                s.append(max(vals, default=0.0))
            rows.append([0.5 * (a + b), *s])
    return np.array(rows).reshape(-1, 3)


def side(scores, t):
    a, b = scores[:, 0].searchsorted([t - 0.22, t + 0.22])
    lo = scores[a:b, 1:]
    if len(lo) < 2 or (np.count_nonzero(lo, axis=0) < 2).any():
        return "unknown"
    z = lo.max(axis=0)
    if z.max() < 1.25 or z.max() < 1.5 * z.min():
        return "unknown"
    return ["near", "far"][z.argmax()]


def boost(scores, t):
    a, b = scores[:, 0].searchsorted([t - 0.18, t + 0.18])
    v = scores[a:b, 1:].max(initial=0)
    return np.clip((v - 1.25) / 1.25, 0, 1)
