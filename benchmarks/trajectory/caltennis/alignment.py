"""Measure east PTS minus west PTS using moving WASB tracks."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import theilslopes

from .geometry import rays


def source_clock(timestamps_s, frames, fps):
    """Map encoded frame indices to the original camera PTS for these sideline pairs."""
    if (timestamps_s.ndim != 1 or len(timestamps_s) < 2 or timestamps_s[0] != 0
            or not np.all(np.diff(timestamps_s) > 0) or not 59 < fps < 61):
        raise ValueError("invalid 60 Hz recording clock")
    # The container FPS and source PTS grid differ. The encoded count over
    # the sidecar duration distinguishes the 60 and 60000/1001 grids.
    hz = min((60., 60000/1001), key=lambda rate: abs(frames / rate - timestamps_s[-1]))
    if abs(timestamps_s[-1] * hz + 1 - frames) > 2:
        raise ValueError("frame count inconsistent with source timestamps")
    # Empirical drop phase from epipolar residuals, shared across recordings
    # with fewer encoded frames. The sideline clips with duplicates use nearest.
    phase = -0.6 if frames < len(timestamps_s) else 0.
    frame_time = np.arange(frames) / hz
    fractional = np.interp(frame_time, timestamps_s, np.arange(len(timestamps_s)))
    index = np.rint(fractional + phase).astype(int).clip(0, len(timestamps_s) - 1)
    return timestamps_s[index], dict(source_hz=hz, phase_frames=phase, encoded_fps=float(fps),
                                     repeats=int(np.count_nonzero(np.diff(index) == 0)),
                                     skips=int(np.maximum(np.diff(index) - 1, 0).sum()))


def retime(track, times, encoded_fps):
    frames = np.rint(track[:, 0] * encoded_fps).astype(int)
    if frames[0] < 0 or frames[-1] >= len(times) or not np.all(np.diff(frames) > 0):
        raise ValueError("invalid frame indices in WASB track")
    t = times[frames]
    # Each repeated image is one exposure. A missing exposure stays a gap.
    keep = np.r_[True, np.diff(t) > 0]
    return np.column_stack((t[keep], track[keep, 1:]))


def interpolate(track, targets):
    right = np.searchsorted(track[:, 0], targets).clip(1, len(track) - 1)
    a, b = track[right - 1], track[right]
    fraction = (targets - a[:, 0]) / (b[:, 0] - a[:, 0])
    xy = a[:, 1:] + fraction[:, None] * (b[:, 1:] - a[:, 1:])
    invalid = ((fraction < 0) | (fraction > 1) | (b[:, 0] - a[:, 0] > 0.022)
               | (np.linalg.norm(b[:, 1:] - a[:, 1:], axis=1) > 145))
    xy[invalid] = np.nan
    return xy


def measure_offset(cameras, west, east, rough, search=3.0):
    if len(west) < 2 or len(east) < 2:
        return rough, 0., 0.
    left, right = cameras
    step = np.linalg.norm(np.diff(west[:, 1:], axis=0), axis=1)
    motion = (step > 3) & (step < 145)
    track = west[np.r_[False, motion] | np.r_[motion, False]]
    baseline = np.subtract(right["position_m"], left["position_m"])
    normals = np.cross(baseline, rays(left, track[:, 1:])) @ np.array(right["world_to_camera"]).T
    normals[:, :2] /= right["focal_px"]
    normals /= np.linalg.norm(normals[:, :2], axis=1)[:, None]

    def score(offset, width):
        xy = interpolate(east, track[:, 0] + offset) - right["principal_px"]
        error = np.sum(xy * normals[:, :2], axis=1) + normals[:, 2]
        return np.nansum(np.exp(-0.5 * (error / width)**2))

    offsets = np.arange(rough - search, rough + search + 0.005, 0.01)
    coarse = np.array([score(t, 9) for t in offsets])
    peak = offsets[np.argmax(coarse)]
    result = minimize_scalar(lambda t: -score(t, 4), bounds=(peak - 0.022, peak + 0.022),
                             method="bounded", options={"xatol": 0.00001})
    return float(result.x), float(-result.fun), float(np.median(coarse))


def robust_clock(samples):
    times, offsets, weight = samples.T
    slope = theilslopes(offsets, times).slope
    intercept = np.median(offsets - slope * times)
    for _ in range(3):
        keep = abs(offsets - slope * times - intercept) < 0.008
        if keep.sum() < 4:
            raise ValueError("insufficient consistent offset measurements")
        slope, intercept = np.polyfit(times[keep], offsets[keep], 1, w=np.sqrt(weight[keep]))
    return intercept, slope


def lock_clock(cameras, windows, rough):
    samples = []
    for start, (west, east) in windows.items():
        coarse, _, _ = measure_offset(cameras, west, east, rough)
        for t in range(start, start + 90, 10):
            block = west[(west[:, 0] > t) & (west[:, 0] < t + 10)]
            offset, support, background = measure_offset(cameras, block, east, coarse, 0.12)
            if support >= 22 and support >= 1.15 * background:
                samples.append((t + 5, offset, support))
    if len(samples) < 10:
        raise ValueError("insufficient motion to lock the clocks")
    samples = np.array(samples)
    # Measure repeatability on disjoint ten-second blocks before fitting all of them.
    residual = np.empty(len(samples))
    for fold in range(2):
        check = np.arange(len(samples)) % 2 == fold
        intercept, slope = robust_clock(samples[~check])
        residual[check] = 1000 * (samples[check, 1] - intercept - slope * samples[check, 0])
    intercept, slope = robust_clock(samples)
    # Estimate the sensitivity of the session clock to removing an entire
    # excerpt, including adjacent rallies that may share localization errors.
    shifts = {}
    for start in windows:
        inside = (samples[:, 0] >= start) & (samples[:, 0] < start + 90)
        if not inside.any():
            continue
        offset, rate = robust_clock(samples[~inside])
        shifts[start] = 1000 * abs(offset - intercept + (rate - slope) * (start + 45))
    return dict(offset_s=intercept, drift=slope, blocks=len(samples),
                heldout_median_ms=float(np.median(abs(residual))),
                heldout_p90_ms=float(np.percentile(abs(residual), 90)),
                leave_window_out_shift_ms=shifts,
                measurements=np.column_stack((samples, residual)).tolist())
