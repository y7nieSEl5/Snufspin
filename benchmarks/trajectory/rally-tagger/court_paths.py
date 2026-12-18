"""Build alternate contact-only tracks from concurrent WASB detections."""

import math

import numpy as np

from stroke_motion import torso


def link(clock, frames):
    """Maintain independent constant-velocity paths. Each detection can be used once."""
    active = []
    paths = []
    for i, (t, frame) in enumerate(zip(clock, frames, strict=True)):
        active = [a for a in active if t - clock[a[-1][0]] <= 0.115]
        points = []
        for x, y, s in sorted(frame, key=lambda q: -q[2]):
            if not any(math.hypot(x - u, y - v) < 8 for u, v, _ in points):
                points.append((x, y, s))
        edges = []
        for j, path in enumerate(active):
            f, x, y, _ = path[-1]
            dt = t - clock[f]
            vx = vy = 0
            if len(path) > 1:
                g, u, v, _ = path[max(0, len(path) - 4)]
                vx = (x - u) / (clock[f] - clock[g])
                vy = (y - v) / (clock[f] - clock[g])
            for m, (u, v, s) in enumerate(points):
                d = math.hypot(x - u, y - v)
                err = math.hypot(x + vx * dt - u, y + vy * dt - v)
                if d < 8 + 3000 * dt and (
                    len(path) == 1 or err < 9 + 750 * dt or d < 10 + 500 * dt
                ):
                    edges.append((err + 0.2 * d + dt * 100 - min(len(path), 5), j, m))
        used = set()
        for _, j, m in sorted(edges):
            if m not in used and active[j][-1][0] != i:
                active[j].append((i, *points[m]))
                used.add(m)
        for m, p in enumerate(points):
            if m not in used:
                paths.append([(i, *p)])
                active.append(paths[-1])
    return paths


def bodies(track, pose):
    if track["video_sha256"] != pose["video_sha256"] or track["id"] != pose["id"]:
        raise ValueError("Wrong players")
    side = "far" if track["camera"]["position_m"][0] < 0 else "near"
    pc = np.asarray(pose["timestamps_s"])
    if len(pc) != len(pose["frames"]) or np.any(np.diff(pc) <= 0):
        raise ValueError("Invalid player clock")
    far = [[q for p in r[side] if (q := torso(p)) is not None] for r in pose["frames"]]
    for t in track["frame_times_s"]:
        j = pc.searchsorted(t)
        ix = min(
            range(max(0, j - 1), min(len(pc), j + 1)),
            key=lambda i: abs(pc[i] - t),
            default=None,
        )
        yield far[ix] if ix is not None and abs(pc[ix] - t) < 0.04 else []


def alternate(track, frames, pose=None):
    """Rank sustained paths by travel, court alignment and optional far-player proximity."""
    clock = track["frame_times_s"]
    if not np.all(np.diff(clock) > 0):
        raise ValueError("Invalid clock")
    cam = track["camera"]
    target = [23.77 if cam["position_m"][0] < 0 else 0, 5.485, 1.0]
    ray = np.array(cam["world_to_camera"]) @ (np.array(target) - cam["position_m"])
    centre = cam["principal_px"][0] + cam["focal_px"][0] * ray[0] / ray[2]
    scale = cam["focal_px"][0] / ray[2]
    people = list(bodies(track, pose)) if pose else None
    best = {}
    for path in link(clock, frames):
        if len(path) < 5:
            continue
        a = np.asarray(path)
        if np.linalg.norm(np.ptp(a[:, 1:3], axis=0)) < 12:
            continue
        quality = np.minimum(a[:, 3], 2).mean()
        if quality < 0.25:
            continue
        support = min(1.0, len(path) / 20) + quality * 0.35
        for i, x, y, s in path:
            score = support - 0.15 * abs(x - centre) / scale
            if people is not None:
                dist = min(
                    (math.dist(c, [x, y]) / h for c, h, _ in people[i]), default=5.0
                )
                score += max(0, 2 - dist)
            if score > best.get(i, (-0.4,))[0]:
                best[i] = score, [x, y]
    return dict(
        track, samples=[{"time_s": clock[i], "pixel": best[i][1]} for i in sorted(best)]
    )


def build_view(track, ordinary, weak, pose=None, zoom=None, lens=None):
    """Map native candidates to the same virtual camera used by the contact model."""
    for cache in (ordinary, weak, zoom):
        if cache is not None and cache["video_sha256"] != track["video_sha256"]:
            raise ValueError("Unmatched detector input")
    if weak["different"]:
        raise ValueError("Weak peak extraction changed the strong candidates")
    frames = [a + b for a, b in zip(ordinary["blobs"], weak["weak"], strict=True)]
    if zoom is not None:
        frames = [a + b for a, b in zip(frames, zoom["blobs"], strict=True)]
    if lens:
        if track["camera"]["image_size_px"] != list(lens.size):
            raise ValueError("Different lens")
        frames = lens.candidates(frames, {})[0]
    return alternate(track, frames, pose)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    from lens import Lens

    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "track",
        "ordinary",
        "weak",
        "output",
        "--players",
        "--zoom",
        "--lens",
    ):
        p.add_argument(name, type=Path)
    args = p.parse_args()

    def read(path):
        return json.loads(path.read_text()) if path else None

    track = read(args.track)
    lens = (
        Lens.from_calibration(read(args.lens), track["camera"]["image_size_px"])
        if args.lens
        else None
    )
    trial = build_view(
        track,
        read(args.ordinary),
        read(args.weak),
        read(args.players),
        read(args.zoom),
        lens,
    )
    with args.output.open("x") as f:
        print(json.dumps(trial, allow_nan=False), file=f)
