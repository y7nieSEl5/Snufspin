"""Conservative experimental recovery. Keep previous decisions and their timing."""

import numpy as np

from serve_arc import positions


def departure(points, t):
    """Check the measured outgoing path and project it back toward contact.

    Coordinates and velocities are image quantities scaled at the far baseline.
    They are not estimates of metric flight speed or true contact height.
    """
    dt = points[:, 0] - t
    near = points[abs(dt) <= 0.08, 1:]
    after = (dt >= 0.05) & (dt <= 0.35)
    if len(near) < 2 or after.sum() < 5:
        return False
    x, y = np.median(near, axis=0)
    if abs(x) > 7.5 or abs(y) > 4.5:
        return False
    u = dt[after]
    mat = np.column_stack([np.ones_like(u), u])
    obs = points[after, 1:]
    good = np.ones(len(u), bool)
    for _ in range(3):
        if good.sum() < 4:
            return False
        line = np.linalg.lstsq(mat[good], obs[good], rcond=None)[0]
        err = np.linalg.norm(mat @ line - obs, axis=1)
        good = err <= max(0.35, 1.8 * np.median(err))
    inliers = err < 0.35
    if inliers.mean() < 0.6 or np.ptp(u[inliers]) < 0.15:
        return False
    # A mostly vertical rise is also consistent with a service toss. The
    # lateral requirement deliberately gives up straight down-the-line shots.
    return bool(abs(line[1, 0]) >= 2 and np.linalg.norm(line[0] - [x, y]) <= 3)


def select(track, base, proposals, probability=None, phase=None, threshold=0.65):
    """Corroborate fixed proposals and optional learned proposals independently."""
    from court_contacts import additions
    from reacquire_net import additions as learned

    if (probability is None) != (phase is None):
        raise ValueError("Expected both neural signals")
    old = [(t, 1.0) for t in base]
    _, candidates = additions(old, {"restart": proposals})
    points = positions(track)
    keep = list(base)
    for item in candidates:
        t = item["time"]
        if item["reason"] == "serve" or departure(points, t):
            keep.append(t)
    if probability is not None:
        clock = np.asarray(track["frame_times_s"])
        ts = np.arange(len(probability)) / 30
        if len(phase) != len(ts) or len(ts) != int(clock[-1] * 30) + 1:
            raise ValueError("Wrong signal clock")
        for t in learned(clock, keep, probability, threshold):
            if t in keep:
                continue
            if phase[abs(ts - t) <= 0.1].max(initial=0) >= 0.8 and departure(points, t):
                keep.append(t)
    return sorted(keep)


def recover(track, frame, alternate, signal, base, pose=None):
    """Run after refinement. Return new times only, leaving the base immutable."""
    from pathlib import Path

    import court_contacts
    from phase_model import continuous, features, phases
    from reacquire_net import encode, predict

    if any(track[k] != alternate[k] for k in ("id", "video_sha256", "camera", "frame_times_s")):
        raise ValueError("Different alternate source")
    if pose is not None and any(track[k] != pose[k] for k in ("id", "video_sha256")):
        raise ValueError("Different pose source")
    if any(not np.isfinite(t) or not 0 <= t <= track["frame_times_s"][-1] + 1e-4 for t in base):
        raise ValueError("Invalid base time")
    nets = court_contacts.models()
    m = continuous(track, pose, nets[0])
    other = continuous(alternate, pose, nets[0])
    width = 16 if pose is None else 24
    x = np.hstack([encode(track, frame, m)[:, :width], encode(alternate, signal, other)[:, :width]])
    checkpoint = "reacquire-ball.npz" if pose is None else "reacquire-motion.npz"
    scores = predict(x, Path(__file__).with_name(checkpoint))
    phase = phases(nets[1], features(alternate, signal, other))[:, 0]
    rows = court_contacts.proposals(alternate, signal, pose, [(t, 1.0) for t in base], nets)
    out = select(alternate, base, rows, scores, phase)
    return [t for t in out if t not in base]


def merge(motion, ball):
    """Take motion-assisted times first when the two rescans overlap."""
    keep = list(motion)
    for t in ball:
        if all(abs(t - u) >= 0.45 for u in keep):
            keep.append(t)
    return sorted(keep)


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("track", "frames", "alternate", "signal", "selected", "output", "--players"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--ball-fallback", nargs=2, type=Path, metavar=("TRACK", "FRAMES"))
    args = parser.parse_args()
    if args.ball_fallback and not args.players:
        parser.error("Use --players with --ball-fallback or run the ball pass alone")

    def read(p):
        return json.loads(p.read_text()) if p else None

    tr = read(args.track)
    selected = read(args.selected)
    if any(tr[k] != selected[k] for k in ("id", "video_sha256")):
        raise ValueError("Different selection source")
    new = recover(tr, read(args.frames), read(args.alternate), read(args.signal),
                  [p["time_s"] for p in selected["hits"]], read(args.players))
    if args.ball_fallback:
        alt, sig = map(read, args.ball_fallback)
        ball = recover(tr, read(args.frames), alt, sig, [p["time_s"] for p in selected["hits"]])
        new = merge(new, ball)
    with args.output.open("x") as stream:
        json.dump(dict(id=tr["id"], video_sha256=tr["video_sha256"], additions_s=new),
                  stream, allow_nan=False)


if __name__ == "__main__":
    main()
