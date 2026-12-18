"""Experimental offline check for a serve toss mistaken for racket contact."""

import numpy as np

from frame_score import peaks


def _decision(start, times, xy, proposals):
    dt = times - start
    # A return can also start with a vertical arc. Require a break before launch.
    if np.count_nonzero((dt > -0.30) & (dt < -0.05)) >= 4:
        return None
    rising = (dt >= 0.05) & (dt <= 0.50)
    u = dt[rising]
    if len(u) < 8 or np.ptp(u) < 0.30:
        return None
    x = xy[rising]
    # Short, nearly vertical toss at roughly fixed depth in normalized image coordinates.
    vx, x0 = np.polyfit(u, x[:, 0], 1)
    a, vy, y0 = np.polyfit(u, x[:, 1], 2)
    if a <= 0:
        return None
    apex = -vy / (2 * a)
    rise = -(vy * u[-1] + a * u[-1] ** 2)
    if not 0.45 <= apex <= 1.5 or rise < 0.05 or abs(vx * u[-1]) > 0.35 * rise:
        return None
    fit = np.c_[vx * u + x0, (a * u + vy) * u + y0]
    if np.linalg.norm(x - fit, axis=1).mean() > 0.005:
        return None

    # A strike needs an event peak as the ball descends, followed by a
    # sustained departure from the toss axis. The apex alone is insufficient.
    for hit, score in proposals:
        delay = hit - start
        if not apex <= delay < min(2 * apex, 1.8):
            continue
        before = (dt >= delay - 0.14) & (dt < delay)
        after = (dt >= delay + 0.03) & (dt < delay + 0.20)
        if min(before.sum(), after.sum()) < 4:
            continue
        offset = xy[:, 0] - (x0 + dt * vx)
        if (
            np.median(abs(offset[before])) > 0.025
            or np.median(xy[before, 1]) >= y0 - 0.025
        ):
            continue
        # Avoid replacing a toss with a switch to a distant, unrelated track.
        if 0.025 < abs(np.median(offset[after])) < 0.30:
            return (hit, score)

    # On a large aborted toss, look for the ball returning to the release
    # region. Use the observed handoff height instead of extrapolating to t=0.
    early = (dt >= 0) & (dt <= 0.12)
    if rise > 0.15 and early.sum() >= 3:
        launch = np.median(xy[early], axis=0)
        down = (dt >= apex + 0.25) & (dt < 2 * apex + 0.20)
        back = (
            down
            & (abs(xy[:, 1] - launch[1]) < 0.05)
            & (abs(xy[:, 0] - launch[0]) < 0.12)
        )
        if back.sum() >= 3 and not np.any(abs(xy[down, 0] - launch[0]) > 0.15):
            return ()
    return None


def correct(track, signal, calls):
    """Return updated (time, score) pairs and a separate list of interventions."""
    clock = np.asarray(track["frame_times_s"])
    if (
        len(clock) != len(signal["frame_times_s"])
        or len(clock) != len(signal["probabilities"])
        or track["id"] != signal["id"]
        or signal["classes"] != ["hit", "bounce", "net"]
        or not np.allclose(
            track["frame_times_s"], signal["frame_times_s"], atol=1e-4, rtol=0
        )
    ):
        raise ValueError("Event and track clocks differ")
    if not calls:
        return [], []
    if not np.all(np.diff([t for t, _ in calls]) > 0):
        raise ValueError("Expected time-ordered contacts")
    ts = np.array([q["time_s"] for q in track["samples"]])
    cam = track["camera"]
    xy = (
        np.array([q["pixel"] for q in track["samples"]]).reshape(-1, 2)
        - cam["principal_px"]
    ) / cam["focal_px"]
    proposals = peaks(signal, 0, 0.40)
    changes = []
    result = []
    for j, (t, p) in enumerate(calls):
        decision = (
            None if j and t - calls[j - 1][0] < 2.5 else _decision(t, ts, xy, proposals)
        )
        if decision is None:
            result.append((t, p))
            continue
        if not decision:
            changes.append(("aborted", t, None))
            continue
        hit, score = decision
        hit = float(clock[np.argmin(abs(clock - hit))])
        # Leave both calls alone if the trajectory break is ambiguous.
        if any(0.10 <= abs(s - hit) < 0.45 for s, _ in calls[j + 1 :]):
            result.append((t, p))
            continue
        if any(abs(s - hit) < 0.10 for s, _ in calls[j + 1 :]):
            changes.append(("paired", t, None))
            continue
        result.append((hit, score))
        changes.append(("strike", t, hit))
    return sorted(result), changes
