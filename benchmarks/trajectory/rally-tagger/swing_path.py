"""Read the playing wrist through preparation, contact and follow-through."""

import math

import numpy as np

from stroke_motion import torso


def path(report, time, item, hand, *, lift_only=False):
    if not item or not hand:
        return {}
    clock = np.asarray(report["timestamps_s"])
    i, j = clock.searchsorted([time - 0.28, time + 0.32])
    # Horizontal is positive toward the racket-hand side for either handedness.
    sign = (1 if item["side"] == "near" else -1) * (1 if hand == "right" else -1)
    pts = []
    for t, frame in zip(clock[i:j], report["frames"][i:j], strict=True):
        for slot in ("near", "far"):
            for player in frame[slot]:
                if player["track_id"] != item["track_id"]:
                    continue
                rep = torso(player)
                if rep:
                    for h, w in rep[2].items():
                        pts.append((t - time, h, sign * w[0], -w[1]))

    def band(h, lo, hi):
        values = [(x, y) for t, k, x, y in pts if k == h and lo <= t < hi]
        if len(values) < 2:
            return None
        return np.median(values, axis=0)

    other = "left" if hand == "right" else "right"
    prep = band(hand, -0.27, -0.12)
    # Include the backswing even if the timestamp lands in the follow-through.
    start = band(hand, -0.19, -0.04)
    contact = band(hand, -0.14, 0.005)
    end = band(hand, 0.12, 0.31)
    if end is None:
        end = band(hand, 0.045, 0.18)
    if start is None:
        start = prep
    support = band(other, -0.19, -0.04)
    finish = band(other, 0.12, 0.31)
    # A two-handed finish can occlude the playing wrist. Use the supporting
    # hand only if both wrists were paired on the backhand side first.
    paired = (
        support is not None
        and start is not None
        and start[0] < -0.05
        and support[0] < -0.05
        and np.linalg.norm(support - start) < 0.13
    )
    lift = None
    lateral = None
    if start is not None and end is not None:
        lift = float(end[1] - start[1])
        lateral = float(start[0] - end[0])
    if paired and finish is not None and lift is None:
        lift = float(finish[1] - support[1])
    if lift_only:
        return {"lift": lift, "sweep": lateral}
    vote = None
    if lateral is not None and start[1] < 0.14 and lift >= 0.07:
        if start[0] > 0.12 and lateral > 0.13 and (prep is None or prep[0] > 0.04):
            vote = "forehand"
        elif start[0] < -0.10 and lateral < -0.13 and (prep is None or prep[0] < -0.04):
            vote = "backhand"
    # A camera-side pass high over a stationary body often belongs to the
    # occluded opponent. A descending preparation is also too early to label.
    static = (item["speed"] < 0.6 and abs(item["dx"]) < 0.25) or (
        contact is not None
        and end is not None
        and np.max(abs(end - contact)) < 0.065
        and (abs(item["dx"]) < 0.22 or item["speed"] < 1.25)
    )
    preparing = (
        prep is not None
        and prep[1] > 0.12
        and lift is not None
        and lift < -0.06
        and end is not None
        and end[1] < 0.12
    )
    return {
        "path_vote": vote,
        "lift": lift,
        "sweep": lateral,
        "paired": bool(paired),
        "unclear": bool(static or preparing),
    }


def revise(stroke, motion):
    if motion.get("unclear"):
        return None
    vote = motion.get("path_vote")
    if not vote:
        return stroke
    if not stroke or stroke == vote:
        return vote
    # Require a decisive sweep before overruling the side of the observed ball.
    if abs(motion["sweep"]) > 0.24 and motion["lift"] > 0.14:
        return vote
    return None


def spin_evidence(original, retry, neural, stroke, motion):
    """Preserve the distinction between a fitted class and a tentative swing cue."""
    fit = original.get("spin")
    extra = retry.get("spin") if retry.get("rms_px", math.inf) <= 4 else None
    source = "trajectory" if fit else None
    if extra and not fit:
        fit, source = extra, "cleaned trajectory"
    lift = motion.get("lift")
    rising = bool(stroke and lift is not None and lift >= 0.16 and not motion.get("unclear"))
    positive = neural is not None and neural > 10 * math.pi  # Stage 2 flat boundary, 300 rpm
    conflict = bool((extra and extra != fit) or (fit == "slice" and rising and positive))
    if conflict:
        return None, None, "conflicting estimates"
    if fit:
        return ("backspin" if fit == "slice" else fit), None, source
    if rising and positive:
        return None, "topspin", "swing + trajectory network"
    return None, None, None
