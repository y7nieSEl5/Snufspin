"""Apply the guarded activity policy to an existing two-path batch without review labels."""

import argparse
from pathlib import Path

import numpy as np
import torch

from activity_decode import decode, protect_motion
from activity_model import load_checkpoint, predict, segments
from quiet_intervals import load, quiet_core
from reproject import write
from score import index, read_rows


def apply(reference, linked, integrity, checkpoints, output, motion=None):
    tracks, contacts = load(reference)
    alternate, extra = load(linked)
    guards = index(read_rows(integrity))
    frames = index(read_rows(reference / "combined/v5b-real/B/frames.jsonl"))
    cues = index(read_rows(motion)) if motion else {}
    if not (tracks.keys() == alternate.keys() == frames.keys() == guards.keys()):
        raise ValueError("Mismatched batch inventory")
    if not cues.keys() <= tracks.keys():
        raise ValueError("Unknown player source")
    models = [load_checkpoint(path) for path in checkpoints]
    rows = []
    for key, track in tracks.items():
        if guards[key]["video_sha256"] != track["video_sha256"]:
            raise ValueError("Unverified stall inventory")
        stalls = guards[key]["stalled_s"]
        quiet = quiet_core(track, alternate[key], contacts[key], extra[key], stalls)
        calls = {"id": key, "hits": contacts[key][0]}
        outputs = [predict(model, track, frames[key], include_scores=True) for model in models]
        scores = np.mean([o.pop("state_scores") for o in outputs], axis=0)
        pred = outputs[0].copy()
        pred["states"] = segments(scores.argmax(1), pred["duration_s"])
        pred["live"] = np.mean([o["live"] for o in outputs], axis=0).tolist()
        plan = decode(
            track,
            frames[key],
            calls,
            pred,
            dict(quiet, stalled_s=stalls),
            "guarded",
            alternate[key],
        )
        rows.append(protect_motion(plan, cues.get(key)))
    write(output, rows)


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "linked", "integrity", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--motion", type=Path)
    apply(**vars(parser.parse_args()))
