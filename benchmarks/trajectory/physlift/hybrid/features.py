"""60 Hz calibrated observations for both selected paths and competing tracklets."""

import numpy as np

from proposals import project

RATE = 60
# observed, offset, ray, camera origin, ground intersection and validity,
# incoming/outgoing motion at three scales, box cues, bounded mass and source.
POSE = slice(35, 39)
WIDTH = 41
ACTIVITY = 18
CONTACT_RADIUS = .20


def boxes(cam, events, times, rng):
    """Two independently moving synthetic players with noisy baseline recovery."""
    result = []
    for side in (0, 1):
        marks = [
            (e["time_s"], e["position_m"])
            for e in events
            if e["kind"] == "hit" and (e["position_m"][0] > 11.885) == side
        ]
        knots = np.arange(-1, times[-1] + 2, 2.0)
        lateral = rng.uniform(3, 8, len(knots))
        longitudinal = rng.normal(24 if side else 0, 1, len(knots))
        for u, p in marks:
            j = np.argmin(abs(knots - u))
            longitudinal[j] = p[0] + rng.normal(0, 0.8)
            lateral[j] = p[1] + rng.normal(0, 0.9)
        feet = np.stack(
            [
                np.interp(times, knots, longitudinal),
                np.interp(times, knots, lateral),
                np.zeros_like(times),
            ],
            1,
        )
        bottom, z = project(cam, feet)
        top, _ = project(cam, feet + [0, 0, 1.8])
        h = np.maximum(1, bottom[:, 1] - top[:, 1])
        result.append(np.c_[bottom[:, 0], bottom[:, 1], h, z > 1])
    return np.stack(result, 1)


def encode_path(cam, t, uv, grid, people=None, mass=None, source=None):
    t = np.asarray(t)
    uv = np.asarray(uv)
    x = np.zeros((len(grid), WIDTH), np.float32)
    if not len(t):
        return x
    assert np.all(np.diff(t) > 0)
    q = (uv - cam["principal_px"]) / cam["focal_px"]
    rays = np.c_[q, np.ones(len(t))] @ cam["world_to_camera"]
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    pos = np.asarray(cam["position_m"])
    distance = -pos[2] / np.minimum(-0.001, rays[:, 2])
    valid = (rays[:, 2] < -0.001) & (distance < 65) & (distance > 0)
    court = pos + distance[:, None] * rays
    ground = np.c_[(court[:, 0] - 11.885) / 11.885, (court[:, 1] - 5.485) / 5.485, distance / 32]
    j = np.searchsorted((t[1:] + t[:-1]) * 0.5, grid)
    offset = (grid - t[j]) * RATE
    x[:, :12] = np.c_[
        abs(offset) < 0.51,
        offset / 6,
        rays[j],
        np.broadcast_to((pos - [11.885, 5.485, 0]) / [16, 10, 5], (len(grid), 3)),
        np.clip(ground[j], -2, 2) * valid[j, None],
        valid[j],
    ]
    # Causal and anticausal differences stay separate at an impulse.
    col = 12
    for lag in (1, 4, 9):
        for sign in (-1, 1):
            other = (np.arange(len(t)) + lag * sign).clip(0, len(t) - 1)
            dt = t[other] - t
            ok = (abs(dt) > 1e-5) & (abs(dt) < 0.12 + lag / 30)
            velocity = (rays[other] - rays) / np.where(ok, dt, 1)[:, None]
            x[:, col : col + 3] = np.arcsinh(8 * velocity[j]) * ok[j, None]
            col += 3
            if col < 35:
                x[:, col] = np.where(ok[j], np.minimum(1, abs(dt[j]) * 6), 1)
                col += 1
    if people is not None:
        for side in range(2):
            u, v, h, seen = people[:, side].T
            dist = np.linalg.norm((uv - np.c_[u, v - 0.5 * h]) / np.maximum(h, 1)[:, None], axis=1)
            x[:, 35 + 2 * side : 37 + 2 * side] = np.c_[
                np.minimum(1, dist[j] / 3) * seen[j], seen[j]
            ]
    if mass is not None:
        x[:, 39] = np.tanh(np.asarray(mass)[j] / 4)
        x[:, 40] = np.asarray(source)[j]
    x[abs(offset) > 6] = 0
    return x


def synthetic(r, rng):
    fps = r["fps"]
    clean = dict(r["flight_states"])
    end = max(
        max(clean, default=0) / fps,
        max(s["time_s"] for s in r["samples"]),
        max((e["time_s"] for e in r["events"]), default=0),
    )
    grid = np.arange(int(end * RATE) + 1) / RATE
    obs = {round(s["time_s"] * fps): s for s in r["samples"]}
    ix = np.array(sorted(obs))
    t = ix / fps
    uv = np.array([obs[i]["pixel"] for i in ix], float)
    keep = np.array([obs[i]["clean"] and i in clean for i in ix])
    if keep.any():
        xyz = np.array([clean[i][:3] for i in ix[keep]])
        projected, z = project(r["camera"], xyz)
        # Replace simulator error, never add noise on top of an already noisy measurement.
        uv[keep] = projected + rng.normal(0, 1.0, projected.shape)
    inside = ((uv >= 0) & (uv < r["camera"]["image_size_px"])).all(1)
    t, uv = t[inside], uv[inside]
    pose = boxes(r["camera"], r["events"], t, rng) if len(t) else None
    return grid, encode_path(r["camera"], t, uv, grid, pose)
