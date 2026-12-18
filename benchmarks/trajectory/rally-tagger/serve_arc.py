"""Far-side service proposals from the rise, descent and outgoing ball flight."""

import numpy as np

from court_contacts import baseline


def positions(track):
    """Image coordinates in units of one meter at the far baseline, y up."""
    center, scale = baseline(track)
    a = np.array([[s["time_s"], *s["pixel"]] for s in track["samples"]], float).reshape(
        -1, 3
    )
    a[:, 1:] = (a[:, 1:] - center) / [scale, -scale]
    return a


def fit(a, t, x):
    u = a[:, 0] - t
    early = (u < -0.18) & (a[:, 2] > 1.4) & (a[:, 2] < 5) & (abs(a[:, 1] - x) < 1.65)
    late = (u >= -0.18) & (u <= 0) & (a[:, 2] > 2) & (abs(a[:, 1] - x) < 0.6)
    out = (u > 0) & (u < 0.36)
    if early.sum() < 8 or late.sum() < 3 or out.sum() < 8:
        return
    if np.ptp(u[early]) < 0.22 or u[out][-1] < 0.29 or np.ptp(u[late]) < 0.03:
        return
    keep = early | late | out
    # Detrend gravity, then fit a continuous pair of flights. Outgoing
    # acceleration absorbs the perspective change approaching the camera.
    u = u[keep]
    xy = a[keep, 1:].copy()
    xy[:, 1] += 4.905 * u**2
    v = np.maximum(u, 0)
    mat = np.column_stack((np.ones(len(u)), u, v, v * v))
    good = np.ones(len(u), bool)
    for _ in range(3):
        coef = np.linalg.lstsq(mat[good], xy[good], rcond=None)[0]
        err = np.linalg.norm(mat @ coef - xy, axis=1)
        good = err < 0.24
        if good.mean() < 0.75:
            return
    (_, h), (vx, vy), dv, quad = coef
    if not 2.0 < h < 3.6 or abs(vx) > 1.6 or not -6 < vy < -1.0:
        return
    rise = u[good & (u < vy / 9.81)]
    if len(rise) < 6 or np.ptp(rise) < 0.20 or (rise[0] - vy / 9.81) ** 2 * 4.905 < 0.7:
        return
    if np.sum(good & (u > 0)) < 8 or np.sum(good & (u <= 0) & (u >= -0.18)) < 3:
        return
    drop = -(vy + dv[1]) * 0.34 - (quad[1] - 4.905) * 0.34**2
    residual = np.minimum(err, 0.24).mean()
    # Require sustained descent towards the court.
    if residual > 0.06 or drop < 0.6 or quad[1] > 4.905:
        return
    return float(residual), float(np.linalg.norm(dv))


def scan(a):
    for t, x, h in a:
        if 2 < h < 3.7 and abs(x) < 5.5:
            lo, hi = np.searchsorted(a[:, 0], [t - 1.16, t + 0.36])
            fitval = fit(a[lo:hi], t, x)
            if fitval is not None:
                yield float(t), fitval[0], fitval[1]


def proposals(paths, calls):
    """Keep the best joint fit within one serve, then check the existing rally."""
    fits = sorted(
        (err, t, name, change)
        for name, a in paths.items()
        for t, err, change in scan(a)
    )
    seen = []
    for err, t, name, change in fits:
        if any(abs(t - u) < 0.45 for u in seen):
            continue
        seen.append(t)
        # Choose the best fit before requiring a strike. A worse fit on
        # the same descent can invent a velocity jump on an unhit toss.
        if change < 3:
            continue
        # Protect active exchanges. Permit one isolated call during the toss.
        prior = [v for v, _ in calls if 0 < t - v < 2.5]
        if len(prior) > 1 or any(0 <= v - t < 0.45 for v, _ in calls):
            continue
        old = prior[0] if prior else None
        if old is not None:
            if not 0.15 < t - old < 1.45 or any(0 < old - v < 2.5 for v, _ in calls):
                continue
            if t - old >= 0.45:
                a = paths[name]
                launch = a[abs(a[:, 0] - old) < 0.08]
                x = a[np.searchsorted(a[:, 0], t), 1]
                if len(launch) < 3 or not (
                    abs(np.median(launch[:, 1]) - x) < 1.65
                    and 0.4 < np.median(launch[:, 2]) < 2
                ):
                    continue
        yield {
            "reason": "serve",
            "time": t,
            "previous": old,
            "view": name,
            "error": err,
            "score": 1 - err / 0.12,
        }
