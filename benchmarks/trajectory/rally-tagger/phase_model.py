"""Offline continuous swing proposals and ball-conditioned phase prediction."""

import numpy as np
import torch
from torch import nn

from contact_timing import MIN_GAP
from stroke_net import WIDTH, sequences

HZ = 30


def grid(track):
    return np.arange(int(track["frame_times_s"][-1] * HZ) + 1) / HZ


@torch.inference_mode()
def continuous(track, players, model):
    """Scan every 30 Hz center. Both views must point to the same player."""
    times = grid(track)
    n = len(times)
    result = np.zeros((n, 2, 4), np.float32)
    if players is None:
        return result
    # Chunks with overlapping context bound memory and avoid forward padding artifacts.
    for start in range(0, n, 900):
        count = min(900, n - start)
        center = times[start] + (count // 2) / HZ
        rows = sequences(track, players, [center], count // 2)
        if not rows:
            continue
        x = torch.from_numpy(np.stack([r[3] for r in rows]))
        masked = x.clone()
        masked[:, :, -3:] = 0
        logits = model(torch.cat((x, masked)))
        both = torch.stack(logits.sigmoid().chunk(2), -1).numpy()
        for (_, _, side, arr), scores in zip(rows, both, strict=True):
            visible = (arr[:, [14, 17]] > 0).any(1)
            valid = np.convolve(visible, np.ones(WIDTH), mode="valid")[:count] >= 4
            dst = result[start : start + count, int(side == "far")]
            p = scores[:count]
            take = valid & (p.min(1) > dst[:, :2].min(1))
            dst[take, :2] = p[take]
            # Relative wrist speed and closest visible wrist to ball, per player.
            joints = arr.reshape(-1, 9, 3)
            wrists = joints[:, 4:6, :]
            vel = np.linalg.norm(wrists[2:, :, :2] - wrists[:-2, :, :2], axis=2) * 5
            vel *= wrists[2:, :, 2] * wrists[:-2, :, 2]
            offset = WIDTH // 2
            speed = np.clip(vel.max(1)[offset - 1 : offset - 1 + count] / 3, 0, 1)
            dst[:, 2] = np.maximum(dst[:, 2], speed * valid)
            dist = np.linalg.norm(wrists[:, :, :2] / 3 - joints[:, 8:9, :2], axis=2)
            proximity = np.exp(-2 * dist) * wrists[:, :, 2] * joints[:, 8:9, 2]
            dst[:, 3] = np.maximum(dst[:, 3], proximity.max(1)[offset : offset + count] * valid)
    return result


def observations(track):
    clock = np.array(track["frame_times_s"])
    obs = np.full((len(clock), 2), np.nan)
    ts = np.array([s["time_s"] for s in track["samples"]])
    if not len(ts):
        return obs
    ix = clock.searchsorted(ts - 0.0001)
    if (
        np.any(ix >= len(clock))
        or np.any(np.diff(ix) <= 0)
        or not np.allclose(clock[ix], ts, atol=0.0001, rtol=0)
    ):
        raise ValueError("Wrong observation clock")
    obs[ix] = [s["pixel"] for s in track["samples"]]
    return obs


def recover(clock, obs, points):
    """Extend a moving track from either side, accepting only coherent measured runs."""
    if len(points) != len(clock) or len(clock) != len(obs):
        raise ValueError("Wrong video length")
    ix = np.flatnonzero(np.isfinite(obs).all(1))
    best = {}
    for direction in [1, -1]:
        ordered = ix[::direction]
        for j in range(2, len(ordered)):
            i = ordered[j]
            end = ordered[j + 1] if j + 1 < len(ordered) else (-1 if direction < 0 else len(clock))
            if abs(end - i) <= 1:
                continue
            a, b, c = ordered[j - 2 : j + 1]
            if abs(clock[c] - clock[a]) > 0.12:
                continue
            v = (obs[c] - obs[a]) / (clock[c] - clock[a])
            speed = np.linalg.norm(v)
            if (
                not 60 <= speed < 3600
                or np.linalg.norm(obs[a] + v * (clock[b] - clock[a]) - obs[b]) > 6
            ):
                continue
            path = []
            last = i
            pos = obs[i]
            for u in range(i + direction, end, direction):
                if abs(clock[u] - clock[i]) > 0.20 or abs(clock[u] - clock[last]) > 0.055:
                    break
                dt = clock[u] - clock[last]
                xy = points[u, :, :2]
                residual = np.linalg.norm(xy - (pos + v * dt), axis=1)
                strength = points[u, :, 2]
                cost = residual - 0.025 * strength.clip(0, 120)
                ok = (strength >= 14) & (residual <= 6 + min(7, abs(dt) * 150))
                if not ok.any():
                    continue
                k = int(np.argmin(np.where(ok, cost, np.inf)))
                measured = xy[k]
                step = (measured - pos) / dt
                if np.linalg.norm(step) > 4000:
                    break
                v = 0.7 * v + 0.3 * step
                last = u
                pos = measured
                path.append((u, measured, float(cost[k]) + abs(clock[u] - clock[i]) * 15))
            if len(path) < 3 or np.linalg.norm(path[-1][1] - obs[i]) < 7:
                continue
            for u, xy, loss in path:
                if u not in best or loss < best[u][1]:
                    best[u] = (xy, loss)
    result = obs.copy()
    for i, (pt, _) in best.items():
        result[i] = pt
    return result


def with_pixels(track, cache):
    clock = np.array(track["frame_times_s"])
    if (
        str(cache["video_sha256"]) != track["video_sha256"]
        or not np.array_equal(clock, cache["times"])
        or track["camera"]["image_size_px"] != [1920, 1088]
    ):
        raise ValueError("Mismatched proxy")
    xy = recover(clock, observations(track), cache["points"])
    return dict(
        track,
        samples=[
            {"time_s": float(clock[i]), "pixel": xy[i].tolist()}
            for i in np.flatnonzero(np.isfinite(xy).all(1))
        ],
    )


def features(track, frame, motion):
    """30 Hz features from the original event head, associated track and optional arms."""
    times = grid(track)
    clock = np.array(track["frame_times_s"])
    xy = observations(track)
    if (
        track["id"] != frame["id"]
        or frame["classes"] != ["hit", "bounce", "net"]
        or not np.allclose(clock, frame["frame_times_s"], atol=1e-4, rtol=0)
    ):
        raise ValueError("Different event clock")
    ix = np.clip(clock.searchsorted(times - 0.5 / HZ / 2), 0, len(clock) - 1)
    events = np.array(frame["probabilities"])
    p = np.maximum(events[ix], events[np.maximum(0, ix - 1)])
    # Use the nearest observed point within half a 30 Hz sample period.
    ids = np.flatnonzero(np.isfinite(xy).all(1))
    pos = np.zeros((len(times), 2))
    valid = np.zeros(len(times), bool)
    if len(ids):
        right = clock[ids].searchsorted(times)
        a, b = ids[np.maximum(0, right - 1)], ids[right.clip(max=len(ids) - 1)]
        take = np.where(abs(clock[a] - times) < abs(clock[b] - times), a, b)
        valid = abs(clock[take] - times) <= 0.017
        pos[valid] = (xy[take[valid]] - track["camera"]["principal_px"]) / track["camera"][
            "focal_px"
        ]
    vel = np.zeros_like(pos)
    good = valid[1:] & valid[:-1]
    vel[1:] = np.diff(pos, axis=0) * HZ
    good &= np.linalg.norm(vel[1:], axis=1) < 2.5
    vel[1:][~good] = 0
    # No coordinate or sign of horizontal travel is needed to identify a swing.
    return np.c_[
        p,
        valid,
        np.r_[False, good],
        np.abs(vel[:, 0]),
        vel[:, 1],
        np.linalg.norm(vel, axis=1),
        motion[:, :, 2:].reshape(len(times), 4),
    ].astype(np.float32)


class PhaseNet(nn.Module):
    """Contact, bounce, and weakly supervised pre-contact evidence can overlap."""

    def __init__(self):
        super().__init__()
        layers = []
        for i, dilation in enumerate([1, 2, 4, 8]):
            layers.extend(
                [
                    nn.Conv1d(12 if i == 0 else 32, 32, 5, padding=2 * dilation, dilation=dilation),
                    nn.GELU(),
                    nn.Dropout1d(0.1),
                ]
            )
        self.layers = nn.Sequential(*layers, nn.Conv1d(32, 3, 1))

    def forward(self, x):
        return self.layers(x.transpose(1, 2)).transpose(1, 2)


def load_phase(path):
    net = PhaseNet()
    with np.load(path, allow_pickle=False) as data:
        net.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files})
    return net.eval()


@torch.inference_mode()
def phases(net, x):
    return net(torch.from_numpy(x)[None]).sigmoid()[0].numpy()


def decode(clock, base, times, motion, x, z=None, threshold=0.65, alternate=None):
    """Keep timing tied to real frames and compare plausible contacts with nearby preparation."""
    swing = motion[:, :, :2].min(2).max(1)
    if not swing.any():
        return sorted(base)
    current = [t for t, _ in base]

    def span(t, dt=0.1):
        a, b = times.searchsorted([t - dt, t + dt])
        return slice(a, b)

    def peak(arr, t, dt=0.1):
        return float(arr[span(t, dt)].max(initial=0))

    def early(t):
        return (
            z is not None
            and 0 < peak(swing, t) < 0.10
            and peak(z[:, 0], t) < 0.8
            and peak(z[:, 1], t) > 0.75
            and peak(z[:, 2], t) > 0.75
        )

    # First identify maxima, before any exclusion near stronger candidates.
    if z is None:
        q = 0.7 * swing + 0.3 * x[:, 0]
    else:
        q = 0.50 * swing + 0.35 * z[:, 0] + 0.15 * x[:, 0]
    candidates = []
    event = x[:, 0]
    if alternate is not None:
        m2, x2, z2 = alternate
        event = (event + x2[:, 0]) / 2
        swing2 = m2[:, :, :2].min(2).max(1)
        q2 = 0.50 * swing2 + 0.35 * z2[:, 0] + 0.15 * x2[:, 0]
        # Require higher agreement before a new visual track can introduce a call.
        upgrade = (q2 >= 0.75) & (swing2 >= 0.65) & (q2 > q)
        q = np.where(upgrade, q2, q)
        swing_gate = np.where(upgrade, swing2, swing)
    else:
        swing_gate = swing
    for i in np.flatnonzero((q >= threshold) & (swing_gate >= 0.65)):
        u = times[i]
        if q[i] < peak(q, u, 0.25):
            continue
        # Blend the motion peak with the centroid of nearby ball event support.
        w = span(u, 0.20)
        if z is not None and event[w].max() < 0.20:
            continue
        weights = event[w] ** 2
        v = u if not weights.sum() else 0.5 * (u + np.average(times[w], weights=weights))
        t = float(clock[np.argmin(abs(clock - v))])
        if any(abs(t - p) < MIN_GAP for p in current):
            continue
        candidates.append((t, float(q[i])))
    chosen = []
    for t, p in sorted(candidates, key=lambda pair: -pair[1]):
        if all(abs(t - u) >= MIN_GAP for u, _ in chosen):
            chosen.append((t, p))
    if z is None:
        return sorted(list(base) + chosen)

    def confirmed(t):
        return peak(swing, t) >= 0.40 and peak(z[:, 0], t) >= 0.50

    keep = []
    for t, p in base:
        if early(t) and any(0.18 < u - t <= 1.1 and confirmed(u) for u, _ in list(base) + chosen):
            continue
        keep.append((t, p))
    return sorted(keep + chosen)


def corroborate(calls, base, times, gap):
    """Use anchored extensions for high quality local events, even with weak poses."""
    motion, x, z, proposals = gap
    swing = motion[:, :, :2].min(2).max(1)
    result = list(calls)
    for t, p in sorted(proposals, key=lambda c: -c[1]):
        if p < 0.60 or any(abs(t - u) < MIN_GAP for u, _ in result + list(base)):
            continue
        w = abs(times - t) < 0.15
        if not w.any() or z[w, 0].max() < 0.5:
            continue
        if x[w, 3].mean() >= 0.8 or swing[w].max() >= 0.5:
            result.append((t, p))
    return sorted(result)


def combine(clock, times, base, gap=None, restart=None, threshold=0.65):
    m, x, z, original = base
    alternate = restart if restart is not None else gap
    calls = decode(
        clock, original, times, m, x, z, threshold, None if alternate is None else alternate[:3]
    )
    if gap is not None and m[:, :, :2].any():
        calls = corroborate(calls, original, times, gap)
    return calls
