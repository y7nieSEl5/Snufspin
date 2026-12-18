"""Opt-in continuous hit selection with optional measured gap and restart tracks."""

import argparse
import json
from pathlib import Path

import numpy as np

from contact_sequence import contacts
from score import index, read_rows


def extension(track, paths):
    if not paths:
        return None
    tracks, signals = [index(read_rows(path)) for path in paths]
    k = track["id"]
    key = k if k in tracks else "new-" + k
    tr = dict(tracks[key], id=k)
    if any(tr[j] != track[j] for j in ("video_sha256", "camera", "frame_times_s")):
        raise ValueError("Different visual source")
    positions = {s["time_s"]: s["pixel"] for s in tr["samples"]}
    if any(positions.get(s["time_s"]) != s["pixel"] for s in track["samples"]):
        raise ValueError("Visual track overwrites observations")
    return tr, dict(signals[key], id=k)


def infer(
    track,
    frame,
    context,
    players=None,
    dense=None,
    *,
    gap=None,
    restart=None,
    refinement=None,
):
    if refinement not in (None, "timing", "sequence"):
        raise ValueError("Unknown contact refinement")
    if dense is None:
        if gap or restart:
            raise ValueError("Visual replay requires dense report")
        return contacts(track, frame, context, players)
    from contact_timing import load_timing
    from phase_model import combine, continuous, features, grid, load_phase, phases

    timing = load_timing(Path(__file__).with_name("timing-ensemble.npz"))
    net = load_phase(Path(__file__).with_name("phase-earlier.npz"))

    def view(tr, signal):
        m = continuous(tr, dense, timing)
        x = features(tr, signal, m)
        z = phases(net, x)
        calls = contacts(
            tr, signal, context, players, timing_players=dense, timing_model=timing
        )
        return m, x, z, calls

    clock, times = np.asarray(track["frame_times_s"]), grid(track)
    views = (
        view(track, frame),
        view(*gap) if gap else None,
        view(*restart) if restart else None,
    )
    calls = combine(clock, times, *views)
    if not refinement:
        return calls
    from contact_refine import refine

    return refine(
        clock,
        times,
        calls,
        [v[:3] for v in views if v is not None],
        recover=refinement == "sequence",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("track", "frames", "model", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--players", type=Path)
    p.add_argument("--timing-players", type=Path)
    p.add_argument(
        "--refine",
        choices=("timing", "sequence"),
        help="Refine timing and merge competing calls. Sequence also recovers missing exchanges.",
    )
    p.add_argument(
        "--serve-toss",
        action="store_true",
        help="Experimental offline toss correction on the original track after hit selection.",
    )
    for name in ("--gap", "--restart"):
        p.add_argument(name, nargs=2, type=Path, metavar=("TRACK", "FRAMES"))
    args = p.parse_args()

    def one(path):
        if path:
            (item,) = read_rows(path)
            return item

    if args.timing_players:
        import torch

        torch.set_num_threads(1)
    track = one(args.track)
    signal = one(args.frames)
    calls = infer(
        track,
        signal,
        json.loads(args.model.read_text()),
        one(args.players),
        one(args.timing_players),
        refinement=args.refine,
        gap=extension(track, args.gap),
        restart=extension(track, args.restart),
    )
    if args.serve_toss:
        from serve_toss import correct

        calls, _ = correct(track, signal, calls)
    with args.output.open("x") as f:
        print(
            json.dumps(
                {
                    "id": track["id"],
                    "video_sha256": track["video_sha256"],
                    "hits": [{"time_s": t, "score": p} for t, p in calls],
                },
                allow_nan=False,
            ),
            file=f,
        )
