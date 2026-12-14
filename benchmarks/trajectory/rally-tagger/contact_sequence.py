"""Experimental ball-only rescoring of v5b peaks using flight and event context."""

import argparse
import json
from pathlib import Path

import numpy as np

from frame_score import peaks
from score import read_rows
from stroke_motion import racket_support
from swing_support import boost, swings

FLOOR = 0.2


def ray_rates(track):
    """Normalize apparent velocity to a common focal length. Reject isolated jumps."""
    camera = track["camera"]
    ts = np.array([s["time_s"] for s in track["samples"]])
    xy = np.array([s["pixel"] for s in track["samples"]]).reshape(-1, 2)
    uv = (xy - camera["principal_px"]) / camera["focal_px"]
    rays = np.c_[uv, np.ones(len(ts))] @ camera["world_to_camera"]
    angles = (
        1700
        * np.c_[
            np.unwrap(np.arctan2(rays[:, 1], rays[:, 0])),
            np.arctan2(rays[:, 2], np.linalg.norm(rays[:, :2], axis=1)),
        ]
    )
    dt = np.diff(ts)
    if np.any(dt <= 0):
        raise ValueError("Unordered track")
    v = np.diff(angles, axis=0) / dt[:, None]
    speed = np.linalg.norm(v, axis=1)
    keep = (dt < 0.065) & (speed > 25) & (speed < 5000)
    return (ts[1:] - dt * 0.5)[keep], v[keep]


def candidates(track, signal):
    times = np.asarray(signal["frame_times_s"])
    if not len(times) or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid frame clock")
    if (
        track["id"] != signal["id"]
        or signal["classes"] != ["hit", "bounce", "net"]
        or len(times) != len(track["frame_times_s"])
        or len(times) != len(signal["probabilities"])
        or np.any(np.abs(times - track["frame_times_s"]) > 1e-4)
    ):
        raise ValueError("Event and ball clocks differ")
    events = np.asarray(signal["probabilities"])
    ts, v = ray_rates(track)
    result = []
    for t, p in peaks(signal, 0, FLOOR):

        def window(lo, hi, t=t):
            i, j = times.searchsorted([t + lo, t + hi])
            return events[i:j].max(axis=0, initial=0)

        center = window(-0.10, 0.10)
        x = [p, center[1], center[2]]
        slopes = []
        for sign in (-1, 1):

            def side(a, b, sign=sign):
                return window(*sorted([sign * a, sign * b]))

            close, normal = side(0.20, 0.65), side(0.75, 2.15)
            x.extend([close[0], normal[0], close[1], normal[1]])
            for lo, hi in ((0, 0.25), (0.25, 0.75), (0.75, 1.2)):
                a, b = ts.searchsorted(sorted([t + sign * lo, t + sign * hi]))
                vectors = v[a:b]
                n = len(vectors)
                speed = np.linalg.norm(vectors, axis=1)
                good = n >= 3
                velocity = np.median(vectors, axis=0) if good else np.zeros(2)
                x.extend(
                    [min(n / 10, 1), min(np.median(speed) / 800, 1) if good else 0]
                )
                if lo == 0:
                    slopes.append(velocity)
                    x.append(np.clip(velocity[1] / 500, -1, 1))
        before, after = slopes
        x.extend(
            [
                min(np.linalg.norm(after - before) / 500, 1),
                (before @ after)
                / max(1, np.linalg.norm(before) * np.linalg.norm(after)),
            ]
        )
        result.append((t, np.array(x)))
    return result


def fit(x, y, penalty=10.0):
    """Ridge logistic regression. Standardize on the training clips only."""
    mean = x.mean(0)
    scale = x.std(0).clip(0.05)
    a = np.c_[np.ones(len(x)), (x - mean) / scale]
    beta = np.zeros(a.shape[1])
    reg = np.diag([0] + [penalty] * x.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-(a @ beta).clip(-30, 30)))
        h = a.T @ (a * (p * (1 - p))[:, None]) + reg
        step = np.linalg.solve(h, a.T @ (p - y) + reg @ beta)
        beta -= step
        if np.linalg.norm(step) < 1e-7:
            break
    w = beta[1:] / scale
    return {"intercept": float(beta[0] - w @ mean), "weights": w.tolist()}


def predict(items, model):
    out = []
    for t, x in items:
        logit = np.clip(model["intercept"] + x @ model["weights"], -30, 30)
        out.append((t, float(1 / (1 + np.exp(-logit)))))
    return out


def select(items, threshold=0.5, gap=0.0):
    if not gap:
        return sorted((t, p) for t, p in items if p >= threshold)
    calls = []
    for t, p in sorted(items, key=lambda z: -z[1]):
        if p >= threshold and all(abs(u - t) >= gap for u, _ in calls):
            calls.append((t, p))
    return sorted(calls)


def contacts(
    track,
    signal,
    model,
    players=None,
    racket_players=None,
    *,
    timing_players=None,
    timing_model=None,
):
    items = candidates(track, signal)
    ratings = predict(items, model)
    if players is not None and racket_players is not None:
        raise ValueError("Choose one player motion model")
    if players is not None:
        if players["id"] != track["id"]:
            raise ValueError("Wrong player clip")
        ratings = support(ratings, swings(players, track))
    ratings = racket_support(ratings, track, racket_players)
    fixed = select(ratings)
    if timing_players is None:
        return fixed
    if timing_model is None:
        raise ValueError("Timing recovery requires model weights")
    from contact_timing import additions, proposals

    extra = additions(proposals(ratings, track, timing_players, timing_model))
    return sorted(fixed + extra)


def support(ratings, arm):
    # Optional pose evidence can only add a suggestion. This is a selection score.
    return [(t, min(1.0, p + 0.25 * boost(arm, t))) for t, p in ratings]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("track", "frames", "model", "output"):
        parser.add_argument(name, type=Path)
    pose = parser.add_mutually_exclusive_group()
    pose.add_argument(
        "--racket-players",
        type=Path,
        help="optional dense pose report for wrist and ball proximity",
    )
    pose.add_argument("--players", type=Path, help="optional one-row 10 Hz pose report")
    parser.add_argument(
        "--timing-players",
        type=Path,
        help="Optional 30 Hz poses to recover rejected peaks after the original selector",
    )
    parser.add_argument(
        "--timing-model",
        type=Path,
        help="Override the bundled timing ensemble for --timing-players",
    )
    args = parser.parse_args()
    if args.timing_model and not args.timing_players:
        parser.error("--timing-model requires --timing-players")
    (track,) = read_rows(args.track)
    (signal,) = read_rows(args.frames)
    model = json.loads(args.model.read_text())
    players = None
    if args.players:
        (players,) = read_rows(args.players)
    dense = None
    if args.racket_players:
        (dense,) = read_rows(args.racket_players)
    timing_players = timing_model = None
    if args.timing_players:
        from contact_timing import load_timing

        (timing_players,) = read_rows(args.timing_players)
        timing_model = load_timing(
            args.timing_model or Path(__file__).with_name("timing-ensemble.npz")
        )
    picks = contacts(
        track,
        signal,
        model,
        players,
        dense,
        timing_players=timing_players,
        timing_model=timing_model,
    )
    with args.output.open("x") as f:
        print(
            json.dumps(
                {
                    "id": track["id"],
                    "video_sha256": track["video_sha256"],
                    "hits": [{"time_s": t, "score": p} for t, p in picks],
                }
            ),
            file=f,
        )
