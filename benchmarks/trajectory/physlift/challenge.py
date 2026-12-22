"""Scan measured tracks for local flight, hit, bounce and clutter explanations."""
import argparse
import json
from pathlib import Path

import numpy as np


def fit(dt, pixels, camera, train, kind, player=None):
    # Over a quarter second, model gravity exactly and neglect drag. Solve
    # perspective equations in metres, reweighting by predicted camera depth.
    R = np.array(camera["world_to_camera"])
    C = np.array(camera["position_m"])
    f = np.array(camera["focal_px"])
    uv = (pixels-camera["principal_px"])/f
    rays = R[:2]-uv[:, :, None]*R[2]
    gravity = np.outer(dt**2, [0, 0, -4.903325])
    blocks = [np.ones_like(dt), dt]
    if kind == "hit":
        blocks = [blocks[0], np.minimum(dt, 0), np.maximum(dt, 0)]
    basis = np.kron(np.array(blocks).T, np.eye(3)).reshape(len(dt), 3, -1)
    if kind == "bounce":
        basis[dt>0, :, 3:] *= [.75, .75, -.74]
    A = rays @ basis
    y = (rays @ (C-gravity)[:, :, None])[:, :, 0]
    sigma = [15., 10., 2.] + [22., 15., 8.]*(len(blocks)-1)
    prior = [12., 5., 1.]
    if kind == "bounce":
        sigma[2], prior[2] = .012, .033
    if player is not None:
        sigma[:3], prior = [.85, .85, .85], [*player, 1.]
    reg = np.diag(1/np.array(sigma))
    target = reg @ np.pad(prior, (0, len(sigma)-3))
    weights = np.full(len(dt), 35.)
    for _ in range(5):
        w = weights[train, None]
        X = (A[train]*w[:, :, None]).reshape(-1, len(sigma))
        b = (y[train]*w).ravel()
        x = np.linalg.lstsq(np.vstack((X, reg)), np.r_[b, target], rcond=None)[0]
        points = basis @ x + gravity
        q = (points-C) @ R.T
        z = q[:, 2].clip(1)
        error = np.linalg.norm((q[:, :2]/z[:, None]-uv)*f, axis=1)
        weights = f.mean()/z/3 * np.minimum(1., 5/error.clip(.01))
    if (min(q[:, 2]) < 1 or min(points[:, 2]) < -.12 or max(points[:, 2]) > 6
            or np.linalg.norm(x[3:6]) > 75):
        return np.inf
    if kind == "hit" and (np.linalg.norm(x[:2]-player)>2.4 or x[2]<.10
                           or np.linalg.norm(x[6:])>75):
        return np.inf
    if kind == "bounce" and x[5] >= 0:
        return np.inf
    # Clipped held-out squared reprojection, with a BIC-style split charge.
    return float(np.minimum((error[~train]/3)**2, 9).sum()
                 + (3*np.log(train.sum()) if kind=="hit" else 0))


def compare(dt, pixels, camera, players, train):
    scores = {k:fit(dt, pixels, camera, train, k) for k in ("flight", "bounce")}
    for p in players:
        scores["flight"] = min(scores["flight"], fit(dt, pixels, camera, train, "flight", p))
    scores["hit"] = min((fit(dt, pixels, camera, train, "hit", p) for p in players),
                        default=np.inf)
    scores["clutter"] = 6.*sum(~train)
    alt = min(("flight", "bounce", "clutter"), key=scores.get)
    return dict(alternative=alt, gain=float(scores[alt]-scores["hit"]),
                **{k:float(v) for k, v in scores.items()})


def scan(track, pose):
    ts = np.array([s["time_s"] for s in track["samples"]])
    xy = np.array([s["pixel"] for s in track["samples"]])
    frames = np.array(pose["timestamps_s"])
    for i, t in enumerate(ts):
        idx = np.flatnonzero(abs(ts-t)<.135)
        dt = ts[idx]-t
        if sum(dt<0)<5 or sum(dt>0)<5 or np.diff(dt).max()>.055:
            continue
        # Reserve every third observation globally, including across overlapping windows.
        train = idx%3!=0
        if i%3==0 or min(sum((dt<0)&~train), sum((dt>0)&~train))<2:
            continue
        frame = pose["frames"][np.argmin(abs(frames-t))]
        players = []
        for side in ("near", "far"):
            for p in frame[side]:
                if p["x_m"] is None or not p["box_xyxy_px"]:
                    continue
                x, y, u, v = p["box_xyxy_px"]
                if np.linalg.norm(xy[i]-[(x+u)/2, (y+v)/2]) < 1.55*(v-y):
                    players.append([p["x_m"], p["y_m"]])
        result = compare(dt, xy[idx], track["camera"], players, train)
        yield dict(t=float(t), **result)


def decide(base, rows, windows=None):
    # Only remove an existing event on positive, well-predicted continuation
    # evidence. Missing players or a failed split alone cannot veto a call.
    removed = []
    for t in base:
        nearby = [r for r in rows if abs(r["t"]-t)<.055]
        if (len(nearby)>=3 and all(np.isfinite(r["hit"]) and r["gain"] < -4
                                   and r["alternative"]=="flight" and r["flight"]<6
                                   for r in nearby)):
            removed.append(t)
    added = []
    for r in sorted(rows, key=lambda x:-x["gain"]):
        neighbors = [q for q in rows if abs(q["t"]-r["t"])<.055 and q["gain"]>2]
        if windows is not None and not any(a < r["t"] < b for a, b in windows):
            continue
        if (len(neighbors)>=2 and r["gain"]>6 and r["hit"]<22
                and all(abs(r["t"]-t)>.25 for t in base+added)):
            added.append(r["t"])
    return added, removed


def matched(calls, truth, tol=.1):
    pending = sorted(calls)
    found = []
    for t in sorted(truth):
        while pending and pending[0]<t-tol:
            pending.pop(0)
        if pending and pending[0]<=t+tol:
            found.append(t)
            pending.pop(0)
    return found


def load(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as f:
        yield from map(json.loads, f)


def benchmark(root, review):
    totals = np.zeros((2, 3), dtype=int)
    report = {}
    for k in ("mar4", "mar9", "oct2"):
        track = next(r for r in lines(root/f"verify-{k}/tracks.jsonl") if r["id"].endswith("_branch"))
        pose = load(review/f"players/{k}/players.json")
        folder = root/"final-branch"/k
        physics = {r["id"]:r for r in lines(folder/"physics.jsonl")}
        hits = [h for h in next(lines(folder/"events.jsonl"))["hits"]
                if not (physics[h["id"]].get("classification") or {}).get("review_only")]
        base = [h["time_s"] for h in hits]
        durations = {r["id"]:r["input"]["duration_s"] for r in lines(folder/"shots.jsonl")}
        windows = [(h["time_s"], h["time_s"]+durations[h["id"]]) for h in hits]
        rows = list(scan(track, pose))
        unrestricted, _ = decide(base, rows)
        added, removed = decide(base, rows, windows)
        # Labels only enter the scorer, after proposals and vetoes are frozen.
        truth = load(root.parent/"refs.json")[k]["truth"]
        new = [t for t in base if t not in removed]+added
        for i, calls in enumerate((base, new)):
            totals[i] += [len(calls), len(matched(calls, truth)), len(matched(calls, truth, .05))]
        print(k, "add", added, "remove", removed, "gained", set(matched(new, truth))-set(matched(base, truth)),
              "lost", set(matched(base, truth))-set(matched(new, truth)))
        if k=="mar4":
            for t in (7.325, 54.230):
                print(t, max((r for r in rows if abs(r["t"]-t)<.1), key=lambda r:r["gain"], default=None))
        report[k] = dict(added=added, unrestricted=unrestricted, removed=removed, base=base,
                         rows=[{k:v if isinstance(v,str) or np.isfinite(v) else None
                                for k,v in r.items()} for r in rows])
    print("calls, matches at 100 and 50 ms", totals)
    Path("challenge.json").write_text(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("spacing", type=Path)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    benchmark(args.spacing, args.review)
