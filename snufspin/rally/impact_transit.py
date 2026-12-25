import numpy as np


def evidence(frames, motion, limit=14):
    """Combine a peak's color change with independent heatmap support at the same time."""
    if len(frames) != len(motion):
        raise ValueError("Mismatched frame count")
    values = np.zeros((len(frames), limit, 4), dtype=np.float32)
    for i, (points, frame) in enumerate(zip(frames, motion, strict=True)):
        for n, (x, y, s) in enumerate(frame[:limit].tolist()):
            if s < 12:
                break
            values[i, n, :3] = [x, y, s]
        for x, y, conf in points:
            d2 = (values[i, :, 0] - x) ** 2 + (values[i, :, 1] - y) ** 2
            j = int(np.argmin(d2))
            if d2[j] <= 9**2 and values[i, j, 2] > 0:
                values[i, j, 3] = max(values[i, j, 3], min(conf, 1))
            else:
                k = int(np.argmin(values[i, :, 2] + 150 * values[i, :, 3]))
                if values[i, k, 3] == 0:
                    values[i, k] = [x, y, 0, min(conf, 1)]
    return values


def votes(times, points, span=6):
    """Vote for observed points along a short flight, never add extrapolated locations."""
    t = np.asarray(times)
    out = np.zeros(points.shape[:2], dtype=np.float32)
    score = points[:, :, 2] / 100 + points[:, :, 3]
    # Endpoints define a velocity hypothesis. Require supporting interior measurements.
    for lo in range(0, len(t) - span, 512):
        hi = min(lo + 512, len(t) - span)
        first = points[lo:hi, :, :2]
        last = points[lo + span : hi + span, :, :2]
        d = last[:, None, :, :] - first[:, :, None, :]
        dt = t[lo + span : hi + span] - t[lo:hi]
        ds = (d**2).sum(-1)
        eligible = (score[lo:hi, :, None] > 0) & (score[lo + span : hi + span, None, :] > 0)
        valid = (ds >= (dt[:, None, None] * 140) ** 2) & (ds <= (dt[:, None, None] * 3300) ** 2)
        a, u, v = np.nonzero(eligible & valid & (dt[:, None, None] < 0.16))
        if not len(u):
            continue
        i = a + lo
        origin = first[a, u]
        velocity = d[a, u, v] / dt[a, None]
        tolerance = 3.6 + 0.010 * np.sqrt(ds[a, u, v])
        n = np.zeros(len(i), int)
        confidence = score[i, u] + score[i + span, v]
        supported = (points[i, u, 3] + points[i + span, v, 3]).copy()
        mid = []
        for tick in range(1, span):
            pred = origin + (t[i + tick] - t[i])[:, None] * velocity
            residual = points[i + tick, :, :2] - pred[:, None, :]
            dist = np.sum(residual**2, axis=-1)
            dist[score[i + tick] <= 0] = np.inf
            j = dist.argmin(axis=1)
            ok = dist[np.arange(len(i)), j] <= tolerance**2
            n += ok
            confidence += score[i + tick, j] * ok
            supported += points[i + tick, j, 3] * ok
            mid.append((tick, j, ok))
        accepted = (n >= span - 2) & ((supported >= 1) | (confidence >= (span + 1) * 0.4))
        value = ((n + 2 + confidence + supported) / (span + 1)).astype(np.float32)
        for tick, j, ok in [(0, u, accepted), *mid, (span, v, accepted)]:
            good = ok & accepted
            np.maximum.at(out, (i[good] + tick, j[good]), value[good])
    return out
