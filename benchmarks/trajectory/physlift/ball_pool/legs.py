"""Independent line hypotheses from all endpoint pairs. Coordinates are native pixels."""

import cv2
import numpy as np
from scipy.spatial import cKDTree


def project(lens, xy):
    xy = np.asarray(xy, float).reshape(-1, 2)
    if not lens or not lens.d.size or not len(xy):
        return xy
    rays = (xy - lens.k[:2, 2]) / lens.k.diagonal()[:2]
    if lens.fisheye:
        return cv2.fisheye.distortPoints(rays[:, None, :], lens.k, lens.d).reshape(
            -1, 2
        )
    return cv2.projectPoints(
        np.c_[rays, np.ones(len(rays))], np.zeros(3), np.zeros(3), lens.k, lens.d
    )[0].reshape(-1, 2)


def body_mask(xy, people, lens):
    """Mask confident skeleton interiors only. Restore the wrist region per person."""
    blocked = np.zeros(len(xy), bool)
    for person in people:
        if not person.get("keypoints"):
            continue
        pts = np.asarray(person["keypoints"])
        ok = pts[:, 2] >= 0.4
        p = project(lens, pts[:, :2])
        height = person["box_xyxy_px"][3] - person["box_xyxy_px"][1]
        if height <= 0:
            continue
        inside = np.zeros(len(xy), bool)
        torso = [5, 6, 12, 11]
        if all(ok[torso]):
            poly = cv2.convexHull(p[torso].astype("float32"))
            inside |= np.array(
                [cv2.pointPolygonTest(poly, tuple(q), False) > 0 for q in xy], bool
            )
        for a, b in [
            (5, 7),
            (7, 9),
            (6, 8),
            (8, 10),
            (11, 13),
            (13, 15),
            (12, 14),
            (14, 16),
        ]:
            if not (ok[a] and ok[b]):
                continue
            v = p[b] - p[a]
            closest = p[a] + np.clip((xy - p[a]) @ v / max(v @ v, 1), 0, 1)[:, None] * v
            inside |= np.linalg.norm(xy - closest, axis=1) < height * 0.035
        for w in (9, 10):
            if ok[w]:
                inside &= np.linalg.norm(xy - p[w], axis=1) > height * 0.14
        blocked |= inside
    return blocked


def propose(times, clouds, *, cadence=False):
    """Rank diverse line fits without consuming any points or requiring a player."""
    t = np.asarray(times)
    xy = [np.asarray(c, float).reshape(-1, 3) for c in clouds]
    ids = [i for i, c in enumerate(xy) if len(c)]
    seeds = []
    for i in ids:
        for j in ids:
            dt = t[j] - t[i]
            if not 0.025 <= dt <= 0.205:
                continue
            a, b = np.nonzero(np.ones((len(xy[i]), len(xy[j])), bool))
            start = xy[i][a, :2]
            v = (xy[j][b, :2] - start) / dt
            speed = np.linalg.norm(v, axis=1)
            keep = (speed >= 45) & (speed <= 5500)
            if keep.any():
                seeds.append(np.c_[start - v * t[i], v][keep])
    if not seeds:
        return []
    h = np.vstack(seeds)
    distances = np.full((len(h), len(t)), np.inf)
    indices = np.zeros(distances.shape, int)
    for i in ids:
        distances[:, i], indices[:, i] = cKDTree(xy[i][:, :2]).query(
            h[:, :2] + t[i] * h[:, 2:]
        )
    # Repeated images make the apparent exposure time uncertain. Bound slack
    # to avoid allowing a fast seed to collect arbitrarily remote clutter.
    slack = (
        np.minimum(
            14, 0.5 * np.median(np.abs(np.diff(t))) * np.linalg.norm(h[:, 2:], axis=1)
        )
        if cadence
        else np.zeros(len(h))
    )
    mask = distances <= 7 + slack[:, None]
    keep = np.where(mask.sum(1) >= 3)[0]
    if not len(keep):
        return []
    m = mask[keep]
    points = np.zeros((*m.shape, 3))
    for i in ids:
        points[:, i] = xy[i][indices[keep, i]]
    n = m.sum(1)
    center = (m @ t) / n
    d = (t - center[:, None]) * m
    p = points[:, :, :2]
    v = (p * d[:, :, None]).sum(1) / (d * d).sum(1)[:, None]
    origin = (p * m[:, :, None]).sum(1) / n[:, None] - center[:, None] * v
    err = np.linalg.norm(
        p - origin[:, None, :] - t[None, :, None] * v[:, None, :], axis=2
    )
    rms = np.sqrt((err**2 * m).sum(1) / n)
    span = np.where(m, t, -np.inf).max(1) - np.where(m, t, np.inf).min(1)
    travel = span * np.linalg.norm(v, axis=1)
    quality = n + np.log1p(travel / 15) + (points[:, :, 2] * m).sum(1) / n - rms / 3
    if cadence:
        quality = (
            n
            + 2 * np.log1p(travel / 15)
            + (points[:, :, 2] * m).sum(1) / n
            - rms / (3 + slack[keep])
        )
    valid = (travel >= 8) & (span >= 0.025) & (rms <= 5 + slack[keep])
    chosen = []
    for i in np.argsort(-quality, kind="stable"):
        if not valid[i]:
            continue
        obs = {int(j): points[i, j, :2].tolist() for j in np.flatnonzero(m[i])}
        if any(
            sum(
                np.linalg.norm(np.subtract(obs[j], prev[j])) < 8
                for j in obs.keys() & prev.keys()
            )
            >= 0.65 * min(len(obs), len(prev))
            for prev in chosen
        ):
            continue
        chosen.append(obs)
        if len(chosen) == 8:
            break
    return chosen
