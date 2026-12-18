"""Optional, offline post-pass on selected calls. Does not edit reconstruction tracks."""

import numpy as np

import serve_arc
from frame_score import peaks
from phase_model import continuous, features, grid, observations, phases

MODES = ("serve", "timing", "near")


def alternatives(raw, alt, clock, frame, times, phase, calls):
    """Revisit a displaced or missing track only in an existing exchange."""
    for u, p in peaks(frame, 0, 0.70):
        t = float(clock[np.argmin(abs(clock - u))])
        if not any(0.5 < t - v < 2.5 for v, _ in calls):
            continue
        contact = float(phase[abs(times - t) < 0.1].max(initial=0))
        if contact < 0.8:
            continue
        pts = alt[abs(alt[:, 0] - t) < 0.10]
        if len(pts) < 5:
            continue
        xy = np.median(pts[:, 1:], 0)
        x, h = xy
        v = min((v for v, _ in calls), key=lambda v: abs(v - t))
        local = np.linalg.norm(raw[:, 1:] - xy, axis=1)
        if 0.09 < t - v < 0.30 and abs(x) < 7.5 and -1 < h < 5:
            # The initial call has no ball nearby. Wait for the original
            # track to rejoin the alternate at the stronger peak.
            if np.any((abs(raw[:, 0] - v) < 0.08) & (local < 1)):
                continue
            match = raw[(abs(raw[:, 0] - t) < 0.10) & (local < 0.5), 0]
            if len(match) < 3:
                continue
            aligned = float(match[np.argmin(abs(match - t))])
            if abs(aligned - t) > 0.05:
                continue
            yield {
                "reason": "timing",
                "time": aligned,
                "previous": v,
                "score": p,
                "phase": contact,
            }
        elif abs(t - v) >= 0.45 and h < -1:
            # Below the far baseline gate, demand displacement of the
            # original track and a sustained flight up the image.
            if np.any((abs(raw[:, 0] - t) < 0.10) & (local < 2)):
                continue
            flight = alt[(alt[:, 0] > t + 0.08) & (alt[:, 0] < t + 0.25)]
            if len(flight) < 5 or np.ptp(flight[:, 0]) < 0.12:
                continue
            # Reject jumps to another ball, including a stationary one high in the frame.
            dt = flight[:, 0] - t
            fit = np.column_stack([np.ones_like(dt), dt])
            line = np.linalg.lstsq(fit, flight[:, 1:], rcond=None)[0]
            if line[1, 1] < 6 or np.linalg.norm(line[0] - xy) > 2:
                continue
            if np.median(np.linalg.norm(fit @ line - flight[:, 1:], axis=1)) > 0.35:
                continue
            yield {
                "reason": "near",
                "time": t,
                "previous": None,
                "score": p,
                "phase": contact,
            }


def propose(track, calls, views, pose, nets):
    if not np.all(np.diff([v for v, _ in calls]) > 0):
        raise ValueError("Expected ordered calls")
    if pose is not None and any(pose[k] != track[k] for k in ("id", "video_sha256")):
        raise ValueError("Different player source")
    clock = np.asarray(track["frame_times_s"])
    if (
        not np.all(np.diff(clock) > 0)
        or not len(clock)
        or not np.isfinite(clock).all()
        or any(not np.any(abs(clock - t) <= 1e-4) for t, _ in calls)
    ):
        raise ValueError("Invalid clock or calls")
    observations(track)
    paths = {"base": serve_arc.positions(track)}
    result = []
    for name, (alt, frame) in views.items():
        if name == "base" or any(
            track[k] != alt[k]
            for k in ("id", "video_sha256", "camera", "frame_times_s")
        ):
            raise ValueError("Different visual source or reserved view name")
        if len(frame["probabilities"]) != len(clock) or len(
            frame["frame_times_s"]
        ) != len(clock):
            raise ValueError("Different signal length")
        paths[name] = serve_arc.positions(alt)
        m = continuous(alt, pose, nets[0])
        phase = phases(nets[1], features(alt, frame, m))[:, 0]
        for q in alternatives(
            paths["base"], paths[name], clock, frame, grid(alt), phase, calls
        ):
            result.append(dict(q, view=name))
    return list(serve_arc.proposals(paths, calls)) + result


def apply(calls, proposals, modes=MODES):
    """Apply replacements atomically. Never chain edits on a single call."""
    if not set(modes) <= set(MODES):
        raise ValueError("Unknown refinement")
    result = dict(calls)
    available = set(result)
    edits = []
    for q in sorted(proposals, key=lambda q: -q["score"]):
        if q["reason"] not in modes:
            continue
        t, old = q["time"], q["previous"]
        if old is not None and old not in available:
            continue
        if any(v != old and abs(t - v) < 0.45 for v in result):
            continue
        if old is not None:
            del result[old]
            available.remove(old)
        result[t] = q["score"]
        edits.append(q)
    return sorted(result.items()), edits


def main():
    import argparse
    import json
    from pathlib import Path

    from court_contacts import models

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("track", "contacts", "output", "--players"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--view",
        nargs=2,
        type=Path,
        action="append",
        metavar=("TRACK", "EVENTS"),
        default=[],
    )
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    args = parser.parse_args()

    def read(path):
        return json.loads(path.read_text())

    track = read(args.track)
    selected = read(args.contacts)
    if any(track[k] != selected[k] for k in ("id", "video_sha256")):
        raise ValueError("Different contacts")
    calls = [(q["time_s"], q["score"]) for q in selected["hits"]]
    views = {str(i): tuple(map(read, pair)) for i, pair in enumerate(args.view)}
    pose = read(args.players) if args.players else None
    rows = propose(track, calls, views, pose, models() if views else None)
    result, edits = apply(calls, rows, args.modes)
    hits = [{"time_s": t, "score": p} for t, p in result]
    payload = json.dumps(dict(selected, hits=hits, refinements=edits), allow_nan=False)
    with args.output.open("x") as stream:
        print(payload, file=stream)


if __name__ == "__main__":
    main()
