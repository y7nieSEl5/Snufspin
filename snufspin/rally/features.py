import numpy as np

RATE = 60

POSE = slice(35, 39)

WIDTH = 41

ACTIVITY = 18

CONTACT_RADIUS = 0.20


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
