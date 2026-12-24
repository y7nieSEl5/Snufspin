"""Hand releases on the same exposure clock as the host rally."""

import numpy as np

from proposals import project


def serve_window(row, rng):
    # The archive omits the Rust serve flag. Groundstroke openers start at zero.
    # Crops can begin mid-flight, so require a high first hit with no incoming flight.
    if not row["events"]:
        return None
    first = row["events"][0]
    hit = first["time_s"]
    if first["kind"] != "hit" or hit <= 0 or first["position_m"][2] < 2:
        return None
    fps = row["fps"]
    if any(j < hit * fps - 1 for j, _ in row["flight_states"]):
        return None
    duration = rng.uniform(1, 1.8)
    # Include quiet frames before the lift, even for a cropped routine.
    lead = max(0, int(np.ceil((duration + rng.uniform(0.2, 0.8) - hit) * fps)))
    return lead, hit + lead / fps - duration


def serve_arc(position, elapsed, duration):
    """Lift, release, then a ballistic arc ending at the existing strike."""
    lift = 0.18
    u = np.clip(elapsed / lift, 0, 1)
    flight = duration - lift
    v = np.maximum(0, elapsed - lift) / flight
    xyz = np.broadcast_to(position, (len(u), 3)).astype(float).copy()
    xyz[:, 1] += 0.25 * (1 - v)
    xyz[:, 2] = 0.85 + 0.6 * u**2 + (position[2] - 1.45) * v + 4.905 * flight**2 * v * (1 - v)
    return xyz


def partner_arc(origin, rng):
    """A low throw toward a partner, with distance in ground-plane metres."""
    distance = rng.uniform(3, 15)
    duration = max(rng.uniform(0.75, 1.15), distance / 10)
    direction = np.array([11.885, 5.485]) - origin
    angle = np.arctan2(direction[1], direction[0]) + rng.uniform(-0.55, 0.55)
    delta = distance * np.array([np.cos(angle), np.sin(angle)])
    return duration, delta


def throw_path(origin, delta, duration, elapsed):
    u = elapsed / duration
    return np.c_[origin + u[:, None] * delta, 1.2 + 4.905 * duration**2 * u * (1 - u)]


def exposures(camera, xyz, rng):
    xy, z = project(camera, xyz)
    xy += rng.normal(size=xy.shape)
    visible = (z > 0) & np.all((xy >= 0) & (xy < camera["image_size_px"]), axis=1)
    return xy, visible & (rng.random(len(xy)) > 0.2)
