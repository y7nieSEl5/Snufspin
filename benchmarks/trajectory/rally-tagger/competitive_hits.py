"""Detect hits from refined calls, a bidirectional WASB rescan and raw ball components."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np

from contact_flights import cloud, returns, serves
from contact_timing import MIN_GAP
from court_contacts import models
from lens import Lens
from phase_model import continuous, features, grid, phases
from reacquire_net import encode, predict
from reacquire_select import merge, recover


def compete(base, clock, times, contact, swing, service, exchange, near):
    """Resolve duplicate swings and allow a toss fit to challenge an early call."""
    calls = sorted(base)
    changes = []

    def snap(t):
        return float(clock[np.argmin(abs(clock - t))])

    def edit(remove, add, reason):
        kept = [u for u in calls if u not in remove]
        if add is not None:
            if any(abs(add - v) < MIN_GAP for v in kept):
                return
            kept.append(add)
        calls[:] = sorted(kept)
        changes.append({"reason": reason, "removed_s": remove, "added_s": add})

    def arms(t):
        return swing[abs(times - t) < 0.10].max(0, initial=0)

    def opposed(t, u):
        a, b = arms(t), arms(u)
        return max(min(a[0], b[1]), min(a[1], b[0])) >= 0.5

    def strength(t):
        return contact[abs(times - t) < 0.08].max(initial=0)

    for t, u in pairwise(sorted(base)):
        if u - t >= MIN_GAP or t not in calls or opposed(t, u):
            continue
        weak, strong = sorted([t, u], key=strength)
        if strength(weak) < 0.3 and strength(strong) > 0.75:
            edit([weak], None, "duplicate")

    for row in service:
        t = snap(row.time)
        close = [u for u in calls if abs(t - u) < MIN_GAP]
        if not close:
            edit([], t, "toss")
        elif len(close) == 1:
            # Replacing a prior time requires more evidence than filling
            # a gap. Require at least 12 toss and 5 departure bins.
            old = close[0]
            if (
                row.before >= 12
                and row.after >= 5
                and 0.10 < abs(old - t) < 0.25
                and not opposed(old, t)
            ):
                edit([old], t, "serve timing")
        elif (
            len(close) == 2
            and close[0] < t < close[1]
            and not opposed(*close)
            and t - close[0] > 0.25
            and close[1] - t < 0.20
        ):
            edit([close[0]], None, "toss duplicate")

    for row in sorted(exchange, key=lambda r: -r.support):
        edit([], snap(row.time), "return")
    for t in near:
        edit([], snap(t), "near swing")
    return {"hits_s": calls, "changes": changes}


def evidence(tr, fr, ball, signal, calls, caches, pose=None, lens=None):
    if any(tr[k] != ball[k] for k in ("id", "video_sha256", "camera", "frame_times_s")):
        raise ValueError("Mismatched rescan source")
    if pose is not None and any(tr[k] != pose[k] for k in ("id", "video_sha256")):
        raise ValueError("Mismatched pose")
    points = cloud(tr, caches, lens)
    clock = np.asarray(tr["frame_times_s"])
    if any(not 0 <= t <= clock[-1] + 1e-4 for t in calls) or len(set(calls)) != len(
        calls
    ):
        raise ValueError("Invalid calls")
    times = grid(tr)
    timing, net, _ = models()
    hand = continuous(tr, pose, timing)
    empty = np.zeros_like(hand)
    primary = phases(net, features(tr, fr, hand))[:, 0]
    x = features(ball, signal, empty)
    phase = phases(net, x)[:, 0]
    inputs = np.hstack(
        [encode(a, b, empty)[:, :16] for a, b in ((tr, fr), (ball, signal))]
    )
    prob = predict(inputs, Path(__file__).with_name("reacquire-ball.npz"))
    swing = hand[:, :, :2].min(2)
    near = []
    # Motion can strengthen an event on an independent ball track even
    # when the primary track has disappeared near the camera.
    for i in np.argsort(-swing[:, 0], kind="stable"):
        if swing[i, 0] < 0.9:
            break
        t = times[i]
        w = abs(times - t) < 0.15
        if (
            swing[i, 0] == swing[w, 0].max()
            and x[w, 0].max() >= 0.45
            and phase[w].max() >= 0.65
            and any(0.5 < t - u < 2.5 for u in calls)
        ):
            near.append(t)
    return {
        "clock": clock,
        "times": times,
        "contact": primary,
        "swing": swing,
        "service": list(serves(points)),
        "exchange": list(returns(points, ball, signal, calls, times, prob)),
        "near": near,
    }


def rescan(tr, fr, selected, ball, signal, pose=None, motion=None):
    """Reproduce the frozen rescan first. Never edit the reconstruction track."""
    if any(tr[k] != selected[k] for k in ("id", "video_sha256")):
        raise ValueError("Mismatched selection")
    prior = [item["time_s"] for item in selected["hits"]]
    additions = recover(tr, fr, ball, signal, prior)
    if motion:
        if pose is None:
            raise ValueError("Motion track needs pose")
        additions = merge(recover(tr, fr, *motion, prior, pose), additions)
    base = sorted(prior + additions)
    return base


def detect(tr, fr, selected, ball, signal, caches, pose=None, motion=None, lens=None):
    base = rescan(tr, fr, selected, ball, signal, pose, motion)
    data = evidence(tr, fr, ball, signal, base, caches, pose, lens)
    return dict(
        id=tr["id"],
        video_sha256=tr["video_sha256"],
        control_s=base,
        **compete(base, **data),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "track",
        "frames",
        "selected",
        "ball",
        "signal",
        "candidates",
        "output",
        "--zoom",
        "--lens",
        "--players",
    ):
        p.add_argument(arg, type=Path)
    p.add_argument("--motion", nargs=2, type=Path, metavar=("TRACK", "SIGNAL"))
    args = p.parse_args()

    def read(path):
        return json.loads(path.read_text()) if path else None

    tr = read(args.track)
    lens = (
        Lens.from_calibration(read(args.lens), tr["camera"]["image_size_px"])
        if args.lens
        else None
    )
    caches = [read(args.candidates)]
    if args.zoom:
        caches.append(read(args.zoom))
    motion = tuple(map(read, args.motion)) if args.motion else None
    result = detect(
        tr,
        read(args.frames),
        read(args.selected),
        read(args.ball),
        read(args.signal),
        caches,
        read(args.players),
        motion,
        lens,
    )
    with args.output.open("x") as out:
        json.dump(result, out, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
