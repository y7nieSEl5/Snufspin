"""Local evidence from independent incoming and outgoing ball flight hypotheses."""

import numpy as np

NET = 11.885


def flight(camera, obs, time, player_x, sign):
    """Fit a short ballistic segment with a soft prior on contact depth.

    Reverse time for incoming flights so both velocities point away from
    contact. The net-plane feature requires observations spanning the plane.
    """
    missing = np.zeros(5)
    if player_x is None:
        return missing
    dt = sign * (obs[:, 0] - time)
    ix = np.flatnonzero((dt >= 0.015) & (dt <= 0.85))[::sign]
    if len(ix) < 5 or dt[ix[0]] > 0.12:
        return missing
    # Stop at a tracking gap. Try shorter prefixes when a bounce, a second
    # hit or an identity switch invalidates a longer free-flight hypothesis.
    gaps = np.flatnonzero(np.diff(dt[ix]) > 0.095)
    if len(gaps):
        ix = ix[: gaps[0] + 1]
    origin = np.array(camera["position_m"])
    rotation = np.array(camera["world_to_camera"])
    focal = np.array(camera["focal_px"])
    q = (obs[ix, 1:] - camera["principal_px"]) / focal
    rays = rotation[None, :2] - q[:, :, None] * rotation[2]
    for limit in (0.85, 0.55, 0.35, 0.20):
        n = np.searchsorted(dt[ix], limit, side="right")
        if n < 5 or dt[ix[n - 1]] - dt[ix[0]] < 0.1:
            continue
        t = dt[ix[:n], None]
        gravity = t**2 * np.array([0, 0, -4.905])
        a = np.concatenate([rays[:n], rays[:n] * t[:, :, None]], axis=-1).reshape(-1, 6)
        rhs = np.einsum("nij,nj->ni", rays[:n], origin - gravity).ravel()
        # Approximately 7 cm ray residual per 1.5 m of player depth error.
        a = np.vstack([a, [0.047, 0, 0, 0, 0, 0]])
        sol = np.linalg.lstsq(a, np.r_[rhs, 0.047 * player_x], rcond=None)[0]
        start, v = sol[:3], sol[3:]
        xyz = start + t * v + gravity
        view = (xyz - origin) @ rotation.T
        if (view[:, 2] < 1).any():
            continue
        err = np.linalg.norm((view[:, :2] / view[:, 2:] - q[:n]) * focal, axis=1)
        speed = np.linalg.norm(v)
        if (
            abs(start[0] - player_x) > 2.5
            or not 0.05 < start[2] < 3.8
            or xyz[:, 2].min() < -0.15
            or speed > 85
            or np.percentile(err, 85) > 8 * camera["image_size_px"][0] / 1920
        ):
            continue
        toward = np.sign(NET - player_x) * v[0]
        cross = 0
        if abs(v[0]) > 1e-5:
            tau = (NET - start[0]) / v[0]
            if t[0, 0] <= tau <= t[-1, 0] and toward > 0:
                height = start[2] + tau * v[2] - 4.905 * tau**2
                cross = 1 if height >= 0.91 else -1
        return np.array([1, t[-1, 0], speed / 30, toward / 30, cross])
    return missing


def rally_features(row, times, scores, players):
    obs = np.array([[p["time_s"], *p["pixel"]] for p in row["samples"]]).reshape(-1, 3)
    x = [p[3] if p else None for p in players]
    sides = np.array([0 if u is None else np.sign(u - NET) for u in x])
    motion, sequence = [], []
    for i, t in enumerate(times):
        local = []
        context = []
        for sign in (-1, 1):
            local.extend(flight(row["camera"], obs, t, x[i], sign))
            dt = sign * (times - t)
            adjacent = (dt >= 0.25) & (dt <= 2)
            # A candidate on the opposite side supports an exchange. A
            # missing side or a terminal shot supplies no positive evidence.
            for relation in (-1, 1):
                context.append(
                    scores[adjacent & (sides * sides[i] == relation)].max(initial=0)
                )
        motion.append(local)
        sequence.append(context)
    return np.array(motion), np.array(sequence)
