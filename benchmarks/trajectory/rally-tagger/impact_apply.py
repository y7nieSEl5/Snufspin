"""Opt-in offline contact replay using one WASB pass and native video motion."""

import argparse
import json
from pathlib import Path

import torch
from snufspin.video import probe_video

from detect_contacts import select
from frame_score import peaks
from impact_ablation import variants as alternatives
from impact_motion import capture, read
from impact_rank import features, load_net, rank, scores, variants
from lens import Lens
from motion_support import apply
from reproject import write
from score import read_rows
from stereo_audit import replace


def use_motion(original, ranked, ratio=0.5):
    """A large loss of observations flags a possible detector failure."""
    return ranked < ratio * original


def fused_paths(row, cache, motion, lens, ranker, native):
    """Return rectified paths plus native coordinates for optional correction."""
    times = row["frame_times_s"]
    raw = rank(ranker, times, cache["blobs"], motion)
    ranked = dict(variants(row, cache, raw, (0.5,)))["rx50"]
    hidden = scores(native, *features(times, [[] for _ in times], motion, 20))
    independent = dict(variants(row, cache, hidden, (0.5,)))["rx50"]

    def mapped(path):
        return lens.path(path) if lens and lens.d.size else path

    base, detail = mapped(ranked), mapped(independent)
    selected = {i: ranked[i] for i in base} | {i: independent[i] for i in detail}
    return replace(row, base | detail), selected, replace(row, base), replace(row, detail | base)


def track(args):
    (row,) = read_rows(args.track)
    video = probe_video(args.video)
    if (
        list(video.timestamps_s) != row["frame_times_s"]
        or [video.width, video.height] != row["camera"]["image_size_px"]
    ):
        raise ValueError("Video clock or dimensions differ")
    cache = json.loads(args.candidates.read_text())
    peaks = json.loads(args.peaks.read_text())
    lens = Lens.from_calibration(
        json.loads(args.calibration.read_text()), (video.width, video.height)
    )
    # Verify the archived track can be reproduced from this detector and lens.
    apply(row, cache, peaks, lens)
    cache["weak"] = peaks["weak"]
    capture(row["id"], source=(args.video, row), device=args.device, dest=args.motion)
    result, _, ranked, _ = fused_paths(
        row, cache, read(row, args.motion), lens, load_net(args.ranker), load_net(args.native)
    )
    write(args.output, [result])
    if args.ranked:
        write(args.ranked, [ranked])
    if args.trajectory:
        write(args.trajectory, [replace(row, alternatives(row, result)["add"])])
    print("rev50", len(row["samples"]), len(result["samples"]))


def hits(args):
    (row,) = read_rows(args.track)
    (signal,) = read_rows(args.frames)
    key = row["id"]
    if signal["id"] != key or any(
        abs(t - u) > 1e-4
        for t, u in zip(row["frame_times_s"], signal["frame_times_s"], strict=True)
    ):
        raise ValueError("Incompatible contact sources")
    if args.v3:
        (prior,) = read_rows(args.v3)
        if prior["id"] != key:
            raise ValueError("Wrong v3 calls")
        selected, _ = select(key, [e["time_s"] for e in prior["hits"]], signal)
    else:
        selected = [{"time_s": t, "score": p} for t, p in peaks(signal, 0, 0.55)]
    write(args.output, [{"id": key, "video_sha256": row["video_sha256"], "hits": selected}])


if __name__ == "__main__":
    torch.set_num_threads(2)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    first = sub.add_parser("track")
    for name in (
        "video",
        "track",
        "candidates",
        "peaks",
        "calibration",
        "ranker",
        "native",
        "motion",
        "output",
    ):
        first.add_argument(name, type=Path)
    first.add_argument("--ranked", type=Path, help="Auxiliary trajectory for downtime proposals")
    first.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    first.add_argument(
        "--trajectory", type=Path, help="Separate trajectory preserving every original measurement"
    )
    first.set_defaults(run=track)
    last = sub.add_parser("hits")
    for name in ("track", "frames", "output"):
        last.add_argument(name, type=Path)
    last.add_argument("--v3", type=Path)
    last.set_defaults(run=hits)
    args = p.parse_args()
    args.run(args)
