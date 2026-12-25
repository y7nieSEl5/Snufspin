import math


def link(clock, frames, width):
    """Greedy constant velocity gating with a 75 ms gap allowance. No event anchors."""
    tracks, active = [], []
    scale = width / 1920
    for i, frame in enumerate(frames):
        active = [j for j in active if clock[i] - clock[tracks[j][-1][0]] <= 0.075]
        edges = []
        for j in active:
            track = tracks[j]
            f, q = track[-1]
            dt = clock[i] - clock[f]
            x, y = q[:2]
            if len(track) > 1:
                g, prev = track[-2]
                ratio = dt / (clock[f] - clock[g])
                x += (x - prev[0]) * ratio
                y += (y - prev[1]) * ratio
            gate = scale * (10 + dt * (330 if len(track) > 1 else 1500))
            for k, p in enumerate(frame):
                d = math.hypot(x - p[0], y - p[1])
                if d < gate:
                    edges.append((d / scale + dt * 80 - min(4, len(track)), j, k))
        used, taken = set(), set()
        for _, j, k in sorted(edges):
            if j not in used and k not in taken:
                tracks[j].append((i, frame[k]))
                used.add(j)
                taken.add(k)
        for k, p in enumerate(frame):
            if k not in taken:
                active.append(len(tracks))
                tracks.append([(i, p)])
    return tracks
