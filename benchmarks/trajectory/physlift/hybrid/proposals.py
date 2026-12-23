"""Shared detector-to-tracklet interface. Identity stays outside proposal ranking."""

import math
from collections import defaultdict

import numpy as np

K = 8
POSE = slice(18, 23)
PHYS = slice(23, 28)
DIM = PHYS.stop


def project(cam, xyz):
    q = (np.asarray(xyz) - cam["position_m"]) @ np.array(cam["world_to_camera"]).T
    return q[..., :2] / q[..., 2:] * cam["focal_px"] + cam["principal_px"], q[..., 2]


def physical(rays, dt, origin):
    """Fit ballistic p + tv with a weak height and speed prior in ray space."""
    if len(dt) < 4 or np.ptp(dt) < 0.055:
        return np.zeros(5)
    normal = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    a = np.concatenate((normal, normal * dt[:, None, None]), 2).reshape(-1, 6)
    b = (normal[:, :, 2] * (4.905 * dt[:, None] ** 2)).ravel()
    prior = np.array([12, 5.5, 1.3]) - origin
    reg = np.array([0.003, 0.005, 0.025, 0.002, 0.003, 0.006]) ** 2
    state = np.linalg.solve(a.T @ a + np.diag(reg), a.T @ b + reg * np.r_[prior, 0, 0, 0])
    x, y, z = state[:3] + origin
    residual = np.linalg.norm(a @ state - b) / math.sqrt(len(dt))
    conf = np.exp(-residual / 0.08) * min(1, np.ptp(dt) / 0.18)
    if state[:3] @ rays[len(dt) // 2] <= 0 or not (-1 < z < 7 and -7 < y < 18):
        return np.zeros(5)
    return np.r_[np.tanh([(x - 12) / 12, z / 3, state[3] / 20, state[5] / 8]) * conf, conf]


def context(x, y, people):
    best = (float("inf"), [0] * 5)
    for p in people:
        if not p["visible"]:
            continue
        l, t, r, b = p["box_xyxy_px"]
        h = max(b - t, 1)
        dist = math.hypot(max(l - x, x - r, 0), max(t - y, y - b, 0)) / h
        wrists = [
            math.hypot(x - u, y - v) / h for u, v, c in (p.get("keypoints") or [])[9:11] if c > 0.35
        ]
        if dist < best[0]:
            best = (
                dist,
                [
                    min(dist / 2, 1),
                    min([1] + [w / 2 for w in wrists]),
                    bool(wrists),
                    p["edge_clipped"],
                    1,
                ],
            )
    return best[1]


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


def encode(cam, clock, frames, people=None):
    """Frames contain (x, y, raw score, source, training identity) tuples."""
    clock = np.asarray(clock)
    assert len(clock) == len(frames) and np.all(np.diff(clock) > 0)
    n = len(clock)
    x = np.zeros((n, K, DIM), np.float32)
    pixels = np.full((n, K, 2), np.nan)
    target = np.full(n, K, np.int64)
    origin = np.array(cam["position_m"])
    slots = defaultdict(list)
    for tid, track in enumerate(link(clock, frames, cam["image_size_px"][0])):
        ids = np.array([i for i, _ in track])
        t = clock[ids]
        points = np.array([p for _, p in track])
        xy = points[:, :2]
        uv = (xy - cam["principal_px"]) / cam["focal_px"]
        ray = np.c_[uv, np.ones(len(t))] @ cam["world_to_camera"]
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        vel = np.gradient(ray, t, axis=0) if len(t) > 1 else np.zeros_like(ray)
        acc = np.gradient(vel, t, axis=0) if len(t) > 2 else np.zeros_like(ray)
        lo, hi = t.searchsorted(t - 0.12), t.searchsorted(t + 0.12, "right")
        for j, i in enumerate(ids):
            a, b = lo[j], hi[j]
            dt = t[a:b] - t[j]
            residual = np.linalg.norm(ray[a:b] - ray[j] - dt[:, None] * vel[j], axis=1).mean()
            u, v, mass, src, label = points[j]
            score = mass / (1 + mass)
            moving = min(1, np.linalg.norm(vel[j]) * 10)
            rank = min(7, b - a) + moving + score - min(1, residual * 60)
            agree = any(p[3] != src and math.hypot(u - p[0], v - p[1]) < 8 for p in frames[i])
            feat = [
                1,
                *ray[j],
                *np.tanh(vel[j]),
                *np.tanh(acc[j] / 15),
                t[j] - t[a],
                t[b - 1] - t[j],
                max(np.diff(dt), default=0) * 10,
                min(1, residual * 60),
                score,
                src == 1,
                src == 2,
                agree,
                *context(u, v, people[i] if people else []),
                *physical(ray[a:b], dt, origin),
            ]
            slots[i].append((rank, tid, feat, (u, v), label))
    tracks = np.full((n, K), -1)
    for i, items in slots.items():
        for k, (_, tid, feat, pt, positive) in enumerate(sorted(items, reverse=True)[:K]):
            x[i, k], pixels[i, k], tracks[i, k] = feat, pt, tid
            if positive and target[i] == K:
                target[i] = k
    return dict(x=x, pixels=pixels, tracks=tracks, identity=target, t=clock)
