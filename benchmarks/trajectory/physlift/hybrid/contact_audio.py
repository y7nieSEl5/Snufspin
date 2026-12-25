"""Video-clock audio evidence. Positive residual means audio arrives late."""

import json
import subprocess
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d

RATE = 16000
HOP = 0.002


def decode(path):
    """Use decoded PTS (including edit lists), never a fixed AAC priming guess."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,start_time,codec_name,duration",
        "-of",
        "json",
        str(path),
    ]
    streams = json.loads(subprocess.check_output(cmd))["streams"]
    video = next(s for s in streams if s["codec_type"] == "video")
    audio = next((s for s in streams if s["codec_type"] == "audio"), None)
    if audio is None:
        return None, {}
    start = float(video.get("start_time", 0))
    meta = {
        "video_start": start,
        "audio_start": audio.get("start_time"),
        "codec": audio["codec_name"],
    }
    # Keep timestamps until the resampler. Insert leading silence or trim
    # pre-roll relative to the first presented video frame, including gaps.
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-copyts",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-af",
        f"asetpts=PTS-({start})/TB,aresample={RATE}:async=1:first_pts=0",
        "-f",
        "f32le",
        "-",
    ]
    result = subprocess.run(cmd, capture_output=True, check=False)
    if result.returncode:
        meta["error"] = result.stderr.decode(errors="replace")[:150]
        return None, meta
    return np.frombuffer(result.stdout, dtype="<f4"), meta


def flux(x):
    """12 ms Hann windows, 2 ms hop, positive spectral change above 250 Hz."""
    if x is None or len(x) < RATE // 2 or not np.isfinite(x).all():
        return None
    frames = np.lib.stride_tricks.sliding_window_view(x, 192)[::32]
    spec = np.abs(np.fft.rfft(frames * np.hanning(192), axis=1))[:, 3:73]
    change = np.maximum(np.diff(spec, axis=0), 0).sum(1)
    # Window center difference midway at 7 ms; onset response leads the
    # transient by about 3 ms. Define the first evidence sample at 10 ms.
    magnitude = np.pad(change, (5, 0))
    floor = uniform_filter1d(np.minimum(magnitude, np.percentile(magnitude, 95)), 501)
    if np.percentile(magnitude, 99.9) < 1e-4:
        return None
    return np.log1p(magnitude / np.maximum(floor, 1e-4))


def delays(camera, pose, times):
    """Two propagation hypotheses, indexed by court x half, independent of camera end."""
    center = np.array(camera["position_m"])
    clock = np.asarray(pose["timestamps_s"])
    out = np.zeros((len(clock), 2))
    for j, frame in enumerate(pose["frames"]):
        for side in range(2):
            points = [
                [p["x_m"], p["y_m"], 1.2]
                for p in frame["near"] + frame["far"]
                if p["visible"]
                and p["x_m"] is not None
                and p["y_m"] is not None
                and int(p["x_m"] > 11.885) == side
            ]
            if not points:
                points = [[23.77 * side, 5.485, 1.2]]
            out[j, side] = (
                np.median(np.linalg.norm(np.array(points) - center, axis=1)) / 343
            )
    return np.column_stack([np.interp(times, clock, col) for col in out.T])


def sample(signal, times):
    return np.interp(times, np.arange(len(signal)) * HOP, signal, left=0, right=0)


@dataclass
class Sync:
    valid: bool = False
    lag: float = 0.0
    first: float = 0.0
    last: float = 0.0
    contrast: float = 0.0
    reason: str = "few_anchors"
    null_p: float = 1.0


def synchronize(signal, arrivals):
    """Estimate a constant A/V offset from visual peaks only. Refuse unstable fits."""
    if signal is None:
        return Sync(reason="no_signal")
    if len(arrivals) < 6:
        return Sync()
    grid = np.arange(-250, 251) * HOP
    envelope = gaussian_filter1d(np.minimum(signal, 4), 0.014 / HOP)
    curves = sample(envelope, arrivals[:, None, :] + grid[None, :, None]).max(2)
    profile = curves.mean(0)
    lag = grid[profile.argmax()]
    halves = [grid[a.mean(0).argmax()] for a in np.array_split(curves, 2)]
    # Peak height relative to unrelated residual offsets, with a floor
    # to avoid accepting a flat, almost silent recording.
    contrast = (profile.max() - np.median(profile)) / max(0.04, np.std(profile))
    # Destroy cross-anchor alignment but retain the entire lag search.
    # The maximum over all lags must beat the same search under the null.
    rng = np.random.default_rng(730)
    null = np.zeros((499, len(grid)))
    for curve in curves:
        shifts = rng.integers(len(grid), size=(len(null), 1))
        null += curve[(np.arange(len(grid)) + shifts) % len(grid)]
    null_p = (1 + np.sum(null.max(1) >= profile.max() * len(curves))) / 500
    reason = "ok"
    if abs(lag) >= 0.48 or max(abs(h - lag) for h in halves) > 0.045:
        reason = "unstable"
    elif contrast < 3 or null_p > 0.01:
        reason = "weak"
    return Sync(
        reason == "ok",
        float(lag),
        *map(float, halves),
        float(contrast),
        reason,
        float(null_p),
    )


def features(signal, sync, times, delay):
    """60 Hz side evidence, local validity and exact zeros on abstention."""
    out = np.zeros((len(times), 3), np.float32)
    if signal is None or not sync.valid:
        return out
    query = times[:, None] + delay + sync.lag
    values = sample(maximum_filter1d(signal, 11), query)
    valid = (
        (query.min(1) >= 0.01)
        & (query.max(1) < (len(signal) - 1) * HOP - 0.01)
        & (values.max(1) >= np.log1p(5))
    )
    out[valid, :2] = values[valid]
    out[valid, 2] = 1
    return out


def support(signal, sync, times, delay, side):
    """Find a strong transient near a visually owned candidate or abstain."""
    result = np.full(len(times), np.nan)
    if signal is None or not sync.valid:
        return result
    owned = np.flatnonzero(side >= 0)
    q = times[owned] + delay[owned, side[owned]] + sync.lag
    ticks = np.rint(q / HOP).astype(int)[:, None] + np.arange(-20, 21)
    scores = signal[ticks.clip(0, len(signal) - 1)]
    best = scores.argmax(1)
    ok = (
        (ticks[:, 0] >= 0)
        & (ticks[:, -1] < len(signal))
        & (scores.max(1) >= np.log1p(10))
    )
    selected = ticks[np.arange(len(q)), best] * HOP
    result[owned[ok]] = times[owned[ok]] + (selected - q)[ok]
    return result
