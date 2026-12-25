"""Fit a continuous velocity break on the measured source clock."""

import numpy as np


def regress(design, xy):
    """Batch Huber fits, pixels normalized to a 1920-wide image."""
    weight = np.ones(design.shape[:2])
    for _ in range(5):
        transpose = (design * weight[..., None]).transpose(0, 2, 1)
        coef = np.linalg.solve(transpose @ design, transpose @ xy)
        residual = np.linalg.norm(design @ coef - xy, axis=-1)
        weight = 3 / np.maximum(3, residual)
    cost = np.where(residual < 3, residual**2, 6 * residual - 9).sum(axis=1)
    return coef, residual, cost


def breakpoint_fit(obs, peak, radius=0.18):
    """Return (timestamp, estimated uncertainty) or abstain. Times in seconds."""
    local = obs[abs(obs[:, 0] - peak) <= radius]
    if len(local) < 7:
        return None
    t = local[:, 0] - peak
    xy = local[:, 1:]
    grid = np.arange(-100, 101) * 0.001
    dt = t[None, :] - grid[:, None]
    valid = ((dt < 0).sum(1) >= 3) & ((dt >= 0).sum(1) >= 3)
    grid, dt = grid[valid], dt[valid]
    if len(grid) < 5:
        return None
    design = np.stack([np.ones_like(dt), dt.clip(max=0), dt.clip(min=0)], axis=2)
    coef, residual, cost = regress(design, xy)
    i = cost.argmin()
    if i == 0 or i == len(grid) - 1:
        return None
    # Smooth curvature alone (e.g. a lob) is insufficient evidence of impact.
    _, _, smooth = regress(np.stack([np.ones_like(t), t, t * t], axis=1)[None], xy)
    if cost[i] >= 0.65 * smooth[0] or np.median(residual[i]) > 3:
        return None
    good = residual[i] < 6
    for sign in (-1, 1):
        side = sign * dt[i]
        support = side[(side > 0) & good]
        if len(support) < 3 or support.min() > 0.075 or np.ptp(support) < 0.05:
            return None
    jump = np.linalg.norm(coef[i, 1] - coef[i, 2])
    noise = max(1.5, np.median(residual[i]))
    plausible = grid[cost <= cost[i] + 4 * noise**2]
    uncertainty = max(noise / max(jump, 1), np.ptp(plausible) / 4)
    if uncertainty > 0.012 or plausible[0] == grid[0] or plausible[-1] == grid[-1]:
        return None
    return float(peak + grid[i]), float(uncertainty)


def observations(row):
    obs = np.array([[p["time_s"], *p["pixel"]] for p in row["samples"]], float).reshape(
        -1, 3
    )
    if np.any(np.diff(obs[:, 0]) <= 0):
        raise ValueError(
            "Expected one measured point per timestamp in increasing order"
        )
    obs[:, 1:] *= 1920 / row["camera"]["image_size_px"][0]
    return obs


def refine_peaks(row, peaks, threshold=0.4, consensus=False):
    """Preserve candidate identities, scores and suppression decisions."""
    obs = observations(row)
    out = []
    for t, p in peaks:
        fit = breakpoint_fit(obs, t) if p >= threshold else None
        if fit and consensus:
            short = breakpoint_fit(obs, t, 0.125)
            if short is None or abs(short[0] - fit[0]) > 0.008:
                fit = None
        out.append(
            (t if fit is None else fit[0], float(p), None if fit is None else fit[1])
        )
    return out
