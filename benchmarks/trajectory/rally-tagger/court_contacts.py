"""Experimental additions to a frozen list of calls. No edits to original ball tracks."""

import numpy as np

from frame_score import peaks
from phase_model import continuous, features, grid, phases
from service_phase import GRID, evaluate


def baseline(track):
    cam = track["camera"]
    target = [23.77 if cam["position_m"][0] < 0 else 0, 5.485, 0]
    ray = np.array(cam["world_to_camera"]) @ (np.array(target) - cam["position_m"])
    if ray[2] <= 0:
        raise ValueError("Baseline behind camera")
    uv = cam["principal_px"] + np.array(cam["focal_px"]) * ray[:2] / ray[2]
    return uv, cam["focal_px"][0] / ray[2]


def service_score(net, track, t, x, scale, obs):
    # Keep only the possible toss column before contact. A simultaneous
    # ball at the near baseline can otherwise swamp part of the arc.
    dt = obs[:, 0] - t
    close = (abs(obs[:, 1] - x) < 1.25 * scale) & (dt < 0)
    if close[(-1.2 < dt) & (dt < -0.55)].sum() < 6:
        return 0.0
    keep = (dt >= -2) & (dt <= 1.55) & (close | (dt >= 0))
    # A short temporal median rejects a second ball crossing the same column.
    local = obs[keep]
    lo, hi = (local[:, 0].searchsorted(local[:, 0] + u) for u in (-0.15, 0.15))
    keep = np.ones(len(local), dtype=bool)
    for j, (a, b) in enumerate(zip(lo, hi, strict=True)):
        if (
            local[j, 0] < t
            and abs(local[j, 2] - np.median(local[a:b, 2])) > 0.7 * scale
        ):
            keep[j] = False
    sub = dict(
        track, samples=[{"time_s": u, "pixel": [v, w]} for u, v, w in local[keep]]
    )
    starts = t - np.arange(0.55, 1.61, 0.1)
    p = evaluate(net, sub, starts)
    strike = (p[:, :, 3] * (abs(starts[:, None] + GRID - t) < 0.095)).max(1)
    return float((strike * p[:, 13:25, 2].mean(1)).max())


def proposals(track, frame, pose, base, models, restart=None):
    tm, phase, service = models
    times = grid(track)
    motion = continuous(track, pose, tm)
    z = phases(phase, features(track, frame, motion))
    centre, scale = baseline(track)
    obs = np.asarray([[s["time_s"], *s["pixel"]] for s in track["samples"]]).reshape(
        -1, 3
    )
    clock = np.asarray(track["frame_times_s"])
    outgoing = []
    if restart:
        rt, rf = restart
        for other in (rt, rf):
            if other["id"] != track["id"] or not np.allclose(
                clock, other["frame_times_s"], atol=0.0001, rtol=0
            ):
                raise ValueError("Wrong restart clock")
        if (
            rt["video_sha256"] != track["video_sha256"]
            or rt["camera"] != track["camera"]
        ):
            raise ValueError("Wrong restart source")
        rp = np.array([[s["time_s"], *s["pixel"]] for s in rt["samples"]]).reshape(
            -1, 3
        )
        for v, q in peaks(rf, 0, 0.55):
            a = rp[(rp[:, 0] > v - 0.02) & (rp[:, 0] < v + 0.15)]
            if len(a) >= 4 and np.linalg.norm(a[-1, 1:] - a[0, 1:]) > 0.35 * scale:
                outgoing.append((v, a[0, 1:]))
    result = []
    for u, p in peaks(frame, 0, 0.30):
        t = float(clock[np.argmin(abs(clock - u))])
        if any(abs(t - v) < 0.45 for v, _ in base):
            continue
        dt = obs[:, 0] - t
        pts = obs[abs(dt) <= 0.10]
        if len(pts) < 4:
            continue
        x, y = np.median(pts[:, 1:], axis=0)
        side, height = (np.array([x, y]) - centre) / [scale, -scale]
        if abs(side) > 7.5 or not -1.0 < height < 5.0:
            continue
        i = abs(times - t) < 0.10
        arm = motion[i, 1, :2].min(1).max(initial=0)
        speed = motion[i, 1, 2].max(initial=0)
        wrist = motion[i, 1, 3].max(initial=0)
        contact = z[i, 0].max(initial=0)
        near = np.linalg.norm(obs[:, 1:] - [x, y], axis=1) < scale * 2.5
        before = np.count_nonzero(near & (dt < 0) & (dt > -0.20))
        after = np.count_nonzero(near & (dt > 0) & (dt < 0.20))
        score = 0.0
        eligible = abs(side) < 5 and 0.6 < height < 4.5 and min(before, after) >= 4
        if eligible:
            score = service_score(service, track, t, x, scale, obs)
        turn = None
        if speed >= 0.9 and wrist >= 0.8 and p >= 0.4:
            turn = bend(obs, t, scale)
        departure = False
        if eligible:
            # A serve descends from a tight column and leaves it after impact.
            a = obs[(dt > -0.55) & (dt < -0.15) & (abs(obs[:, 1] - x) < 1.25 * scale)]
            b = obs[(dt > 0.18) & (dt < 0.35)]
            if len(a) >= 6 and len(b) >= 4:
                axis = np.median(a[:, 1])
                departure = bool(
                    np.std(a[:, 1]) < 0.30 * scale
                    and np.median(a[:, 2]) < y - 0.35 * scale
                    and 0.30 * scale < abs(np.median(b[:, 1]) - axis) < 3.5 * scale
                )
        joined = False
        if before >= 5 and after <= 2:
            joined = any(
                abs(t - v) < 0.08 and np.linalg.norm(xy - [x, y]) < 0.6 * scale
                for v, xy in outgoing
            )
        result.append(
            {
                "joined": joined,
                "bend": turn,
                "departure": departure,
                "time": t,
                "event": p,
                "phase": float(contact),
                "arm": float(arm),
                "speed": float(speed),
                "wrist": float(wrist),
                "height": float(height),
                "side": float(side),
                "before": before,
                "after": after,
                "serve": score,
            }
        )
    return result


def bend(obs, t, scale):
    """Localize a volley by intersecting incoming and outgoing image velocities."""
    a = obs[abs(obs[:, 0] - t) < 0.32]
    if len(a) < 15 or np.max(np.diff(a[:, 0])) > 0.06:
        return None
    u = a[:, 0] - t
    xy = (a[:, 1:] - a[0, 1:]) / scale
    # Remove approximate gravitational curvature in the far baseline plane.
    xy[:, 1] -= 4.905 * u**2
    best = None
    for k in u[5:-5]:
        if abs(k) > 0.18:
            continue
        design = np.stack([np.ones_like(u), u, np.maximum(0, u - k)], 1)
        beta = np.linalg.lstsq(design, xy, rcond=None)[0]
        err = np.linalg.norm(design @ beta - xy, axis=1).mean()
        if best is None or err < best[0]:
            best = (err, k, beta)
    if best is None:
        return None
    err, k, (_, incoming, change) = best
    if (
        err > 0.10
        or np.linalg.norm(change) < 4
        or min(np.linalg.norm(v) for v in (incoming, incoming + change)) < 2
    ):
        return None
    return float(t + k)


def additions(base, views, services="model", *, guard=True):
    """Choose one proposal per neighborhood and leave every accepted call in place."""
    if services not in ("off", "geometry", "model"):
        raise ValueError("Unknown serve mode")
    items = []
    # Full frame first. A return seen only with zoom needs independent
    # arm evidence because the flight apex can also trigger both ball heads.
    for rank, (name, rows) in enumerate(views.items()):
        for a in rows:
            t = a["time"]
            p = a["event"]
            prior = any(0.5 < t - u < 2.5 for u, _ in base)
            if (
                services != "off"
                and not prior
                and (services == "geometry" or a["serve"] >= 0.70)
                and a["departure"]
            ):
                reason = "serve"
            elif (
                prior
                and p >= 0.65
                and a["phase"] >= 0.8
                and max(a["before"], a["after"]) >= 6
            ):
                if guard and rank and a["arm"] < 0.30:
                    continue
                reason = "return"
            elif (
                prior
                and p >= 0.5
                and a["phase"] >= 0.65
                and a["arm"] >= 0.45
                and min(a["before"], a["after"]) >= 3
            ):
                reason = "swing"
            elif prior and a["joined"] and a["phase"] >= 0.6:
                reason = "restart"
            elif prior and a["bend"] is not None:
                reason = "turn"
                t = a["bend"]
            else:
                continue
            items.append((p, t, reason, name))
    result = [(t, p) for t, p in base]
    changes = []
    for p, t, reason, name in sorted(items, reverse=True):
        if all(abs(t - u) >= 0.45 for u, _ in result):
            result.append((t, p))
            changes.append({"view": name, "reason": reason, "time": t})
    return sorted(result), changes


def models():
    from pathlib import Path

    import torch

    import phase_contacts
    from contact_timing import load_timing
    from phase_model import load_phase
    from service_phase import load

    b = Path(phase_contacts.__file__).parent
    torch.set_num_threads(1)
    return (
        load_timing(b / "timing-ensemble.npz"),
        load_phase(b / "phase-earlier.npz"),
        load(),
    )


def recover(track, base, views, pose, nets, restart=None):
    candidates = {}
    for name, (alt, frame) in views.items():
        if any(
            track[k] != alt[k]
            for k in ("id", "video_sha256", "camera", "frame_times_s")
        ):
            raise ValueError("Different visual source")
        candidates[name] = proposals(alt, frame, pose, base, nets, restart)
    return candidates


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("track", "contacts", "output", "--players"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--view",
        nargs=2,
        type=Path,
        action="append",
        help="Supply the full-frame alternate first, followed by any zoomed views.",
        required=True,
        metavar=("TRACK", "EVENTS"),
    )
    p.add_argument("--restart", nargs=2, type=Path, metavar=("TRACK", "EVENTS"))
    args = p.parse_args()

    def read(path):
        return json.loads(path.read_text()) if path else None

    track = read(args.track)
    calls = read(args.contacts)
    if any(track[k] != calls[k] for k in ("id", "video_sha256")):
        raise ValueError("Different calls")
    base = [(q["time_s"], q["score"]) for q in calls["hits"]]
    views = {str(i): tuple(map(read, pair)) for i, pair in enumerate(args.view)}
    restart = tuple(map(read, args.restart)) if args.restart else None
    trial, changes = additions(
        base, recover(track, base, views, read(args.players), models(), restart)
    )
    with args.output.open("x") as f:
        hits = [{"time_s": t, "score": p} for t, p in trial]
        print(
            json.dumps(dict(calls, hits=hits, changes=changes), allow_nan=False), file=f
        )
