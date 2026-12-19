"""Offline contact hypotheses from measured WASB points in the virtual camera."""

from dataclasses import dataclass

import numpy as np

from court_contacts import baseline
from frame_score import peaks
from serve_arc import positions


@dataclass(frozen=True)
class Turn:
    time: float
    support: float
    height: float
    vx: float
    vy: float
    wx: float
    wy: float
    before: int
    after: int

    def service(self):
        # Judge the impulse only after choosing the best knot. Otherwise a
        # smooth, unhit toss can acquire a fictitious change near its apex.
        return (
            self.before >= 8
            and self.after >= 4
            and self.support >= 10
            and 2 < self.height < 3.5
            and abs(self.vx) < 1
            and -6 < self.vy < -1
            and self.wy > -5
            and np.hypot(self.wx - self.vx, self.wy - self.vy) > 2
            and (abs(self.wx) > 1 or self.wy > 0)
        )


def cloud(track, caches, lens=None):
    """All strong components, including simultaneous balls. Positive y points up."""
    clock = np.asarray(track["frame_times_s"])
    if not len(clock) or not np.all(np.diff(clock) > 0):
        raise ValueError("Invalid clock")
    pools = []
    for cache in caches:
        if cache["video_sha256"] != track["video_sha256"] or len(cache["blobs"]) != len(
            clock
        ):
            raise ValueError("Mismatched detector input")
        pools.append(cache["blobs"])
    frames = [[point for group in row for point in group] for row in zip(*pools)]
    if lens is not None:
        if list(lens.size) != track["camera"]["image_size_px"]:
            raise ValueError("Wrong lens")
        frames = lens.candidates(frames, {})[0]
    center, scale = baseline(track)
    a = np.array(
        [[t, x, y] for t, row in zip(clock, frames) for x, y, m in row if m >= 1.0],
        float,
    ).reshape(-1, 3)
    a[:, 1:] = (a[:, 1:] - center) / [scale, -scale]
    return a[(abs(a[:, 1]) < 7) & (abs(a[:, 2]) < 5)]


def consensus(u, xy, anchors, band):
    """Each anchor paired with a trial impact defines a velocity hypothesis."""
    v = xy[anchors] / u[anchors, None]
    residual = xy[:, None, :] - u[:, None, None] * v
    err = np.sum(residual**2, axis=2)
    j = np.maximum(0, 1 - err / band**2).sum(0).argmax()
    return v[j], err[:, j] < band**2


def local(a, t, x, h):
    u = a[:, 0] - t
    xy = a[:, 1:] - [x, h]
    # Approximate gravity in far-baseline units. These are image fits,
    # not true heights or speeds, especially during departure.
    xy[:, 1] += 4.905 * u**2
    return u, xy


def joint_fit(t, h, u, xy, *, serve):
    """Refit with a shared position, counting each time bin once across scales."""
    mat = np.column_stack((np.ones(len(u)), np.minimum(u, 0), np.maximum(u, 0)))
    coef = np.linalg.lstsq(mat, xy, rcond=None)[0]
    bins = np.floor(u * (20 if serve else 30)).astype(int)
    labels, inverse = np.unique(bins, return_inverse=True)

    def support(residual):
        error = np.linalg.norm(residual, axis=1) / 0.2
        value = np.zeros(len(labels))
        np.maximum.at(value, inverse, np.maximum(0, 1 - (error if serve else error**2)))
        return value.sum()

    score = support(xy - mat @ coef)
    if not serve:
        # Prefer a change of direction over an equally well measured transit.
        line = np.column_stack((np.ones(len(u)), u))
        score -= 0.5 * support(xy - line @ np.linalg.lstsq(line, xy, rcond=None)[0])
    off, vin, vout = coef
    return Turn(
        float(t),
        float(score),
        float(h + off[1]),
        *vin.tolist(),
        *vout.tolist(),
        int(sum(labels < 0)),
        int(sum(labels >= 0)),
    )


def toss(a, t, x, h):
    u, xy = local(a, t, x, h)
    left = (u < -0.02) & (abs(xy[:, 0]) < 1.5) & (a[:, 2] > 1)
    b, z = u[left], xy[left]
    anchors = (
        (b < -0.5) & (abs(z[:, 0]) < -1.6 * b) & (z[:, 1] > -b) & (z[:, 1] < -6 * b)
    )
    if len(b) < 10 or not anchors.any():
        return
    vin, good = consensus(b, z, anchors, 0.20)
    w = b[good]
    apex = vin[1] / 9.81
    if (
        len(w) < 10
        or w.min() > apex - 0.28
        or w.max() < -0.20
        or np.sum(w < apex - 0.15) < 3
        or np.sum(w > apex + 0.06) < 2
        or abs(vin[0]) > 1.25
    ):
        return
    ids = np.flatnonzero(left)[good]
    if np.ptp(a[ids, 2]) < 0.4:
        return
    return vin, ids


def serves(a):
    """Trace each toss through up to four missing 30 Hz samples before departure."""

    def window(t):
        lo, hi = a[:, 0].searchsorted([t - 1.15, t + 0.36])
        return a[lo:hi]

    fits = []
    for t, x, h in a[(a[:, 2] > 1.95) & (a[:, 2] < 3.7) & (abs(a[:, 1]) < 5)]:
        seed = toss(window(t), t, x, h)
        if seed is None:
            continue
        (vx, vy), _ = seed
        for dt in np.arange(5) / 30:
            knot = t + dt, x + vx * dt, h + vy * dt - 4.905 * dt**2
            points = window(knot[0])
            fit = toss(points, *knot) if dt else seed
            if fit is None:
                continue
            u, xy = local(points, *knot)
            right = np.flatnonzero(u > 0.02)
            d, y = u[right], xy[right]
            anchors = (d > 0.18) & (np.linalg.norm(y, axis=1) < d * 14)
            if not anchors.any():
                continue
            _, after = consensus(d, y, anchors, 0.26)
            if after.sum() < 6 or d[after].max() < 0.24 or np.ptp(d[after]) < 0.13:
                continue
            ids = np.r_[fit[1], right[after]]
            fits.append(joint_fit(knot[0], knot[2], u[ids], xy[ids], serve=True))
    seen = []
    for r in sorted(fits, key=lambda r: -r.support):
        if all(abs(r.time - s) > 0.5 for s in seen):
            seen.append(r.time)
            if r.service():
                yield r


def impact(a, t):
    fits = []
    for ti, x, h in a[
        (abs(a[:, 0] - t) <= 0.2)
        & (abs(a[:, 1]) < 6)
        & (a[:, 2] > -0.8)
        & (a[:, 2] < 2.3)
    ]:
        u, xy = local(a, ti, x, h)
        ids = []
        for sign in [-1, 1]:
            j = np.flatnonzero((sign * u > 0.01) & (sign * u <= 0.24))
            anchors = abs(u[j]) > 0.12
            if not anchors.any():
                break
            _, inside = consensus(u[j], xy[j], anchors, 0.2)
            g = j[inside]
            if len(np.unique(u[g])) < 4 or np.ptp(u[g]) < 0.1:
                break
            ids.extend(g)
        else:
            fits.append(joint_fit(ti, h, u[ids], xy[ids], serve=False))
    return max(fits, key=lambda r: r.support, default=None)


def returns(points, track, frame, base, times, rescan):
    # An associated path can also supply weak measurements between strong blobs.
    a = np.vstack([points, positions(track)])
    a = a[np.argsort(a[:, 0], kind="stable")]
    for t, _ in peaks(frame, 0, 0.45):
        if any(abs(t - v) < 0.3 for v in base):
            continue
        lo, hi = a[:, 0].searchsorted([t - 0.45, t + 0.45])
        r = impact(a[lo:hi], t)
        if (
            r is None
            or r.support < 7
            or not any(0.5 < abs(r.time - v) < 2.5 for v in base)
        ):
            continue
        # The controlled rescan often peaks early. Use it to corroborate
        # a reversal but take the timestamp from the measured bend.
        prob = rescan[abs(times - t) < 0.15].max(initial=0)
        reversal = prob >= 0.65 and r.vx * r.wx < 0 and abs(r.vx - r.wx) > 2
        # A rising departure is also a common toss. Require a preceding
        # exchange and sustained support, even for nearly vertical shots.
        rise = (
            r.support >= 9
            and r.wy > 7
            and r.wy - r.vy > 5
            # Reject a dissipative rebound continuing in the same direction.
            # This image-space comparison is only a proxy for ball speed.
            and (r.wy > abs(r.vy) or r.vx * r.wx < 0)
            and any(0.5 < r.time - v < 2.5 for v in base)
        )
        if rise or reversal:
            yield r
