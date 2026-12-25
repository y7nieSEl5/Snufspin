import math

from .reproject import distinct


def transition(a, b, c):
    """Cost in source pixels at 1920px width. Saturate at real impacts."""
    if b is None or c[0] - b[0] > 0.15:
        return 0.0
    dt = c[0] - b[0]
    speed = math.dist(b[1:], c[1:]) / dt
    cost = min(3.0, max(0.0, speed - 3000.0) / 1600.0)
    if a is not None and b[0] - a[0] <= 0.15:
        u = (b[0] - a[0]) / (c[0] - a[0])
        estimate = [x + (y - x) * u for x, y in zip(a[1:], c[1:])]
        err = math.dist(estimate, b[1:])
        # Increase tolerance when interpolating across dropped frames.
        scale = 4 + 800 * dt * (b[0] - a[0])
        cost += min(2.0, 0.55 * math.log1p((err / scale) ** 2))
    return cost


def associate(times, frames, selected, size):
    # Each state holds the last two accepted points. Coalesce expired histories.
    states = {(None, None): (0.0, None)}
    for i, (t, raw) in enumerate(zip(times, frames, strict=True)):
        if not raw:
            continue
        blobs = distinct(raw, size)
        if not blobs:
            continue
        old = selected.get(i)
        choices = []
        for x, y, mass in blobs:
            prior = 0.35 if old is not None and math.dist((x, y), old) < 8 else 0.0
            visual = 0.65 * math.log(blobs[0][2] / mass) - prior
            choices.append(((t, x, y), visual))
        new = {}
        for (a, b), (cost, trace) in states.items():
            if b is not None and t - b[0] > 0.15:
                a = b = None
            elif a is not None and t - a[0] > 0.30:
                a = None
            skip = cost + (2.3 if old is not None else 0.8)
            if (a, b) not in new or skip < new[a, b][0]:
                new[a, b] = skip, trace
            for c, visual in choices:
                value = cost + visual + transition(a, b, c)
                if (b, c) not in new or value < new[b, c][0]:
                    new[b, c] = value, (i, list(c[1:]), trace)
        states = new
    _, trace = min(states.values(), key=lambda item: item[0])
    result = {}
    while trace is not None:
        i, pixel, trace = trace
        result[i] = pixel
    return result
