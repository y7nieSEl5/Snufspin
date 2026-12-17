"""Recompute all variants with date-separated models and the same hit assignment rule."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from contact_sequence import contacts
from contact_timing import load_timing
from phase_fit import attach
from phase_model import continuous, features, grid, load_phase, phases
from phase_replay import GROUPS, TOOLS, dataset
from score import index, read_rows
from sequence_eval import train


def prepare(root, dest):
    dev, rows = dataset(root)
    attach(rows, dest)
    paired = index(read_rows(dest / "paired.jsonl"))
    signals = index(read_rows(dest / "rerun.jsonl"))
    restarted = index(read_rows(dest / "restart.jsonl"))
    restarted_frames = index(read_rows(dest / "restart-frame.jsonl"))
    for group, keys in GROUPS.items():
        context = train([r for r in dev if r["suite"] != group])
        timing = load_timing(
            TOOLS / "timing-ensemble.npz" if group == "september" else dest / (group + ".npz")
        )
        net = load_phase(dest / f"{group}-phase.npz")
        for k in keys:
            r = rows[k]
            if signals["old-" + k]["probabilities"] != r["frame"]["probabilities"]:
                raise ValueError("Frozen event scores changed")
            result = {"clock": r["track"]["frame_times_s"], "times": grid(r["track"])}
            for name, tr, frame in [
                ("base", r["track"], r["frame"]),
                ("gap", dict(paired["new-" + k], id=k), dict(signals["new-" + k], id=k)),
                ("restart", restarted[k], restarted_frames[k]),
            ]:
                mv = r["motion"] if name == "base" else continuous(tr, r["dense"], timing)
                x = features(tr, frame, mv)
                z = phases(net, x)
                result[name + "_motion"] = mv
                result[name + "_features"] = x
                result[name + "_phase"] = z
                result[name + "_calls"] = np.array(
                    contacts(
                        tr,
                        frame,
                        context,
                        r["pose"],
                        timing_players=r["dense"],
                        timing_model=timing,
                    )
                )
                if name == "base" and not np.allclose(
                    r["calls"], result["base_calls"], atol=0.00001
                ):
                    raise ValueError("Changed baseline")
            np.savez_compressed(dest / (k + "-views.npz"), **result)
            labels = {
                s: r.get(s, []) for s in ("truth", "bounces", "unknown_s", "approx_s", "live_s")
            }
            (dest / (k + "-marks.json")).write_text(json.dumps(labels))
            print("verified", k, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    prepare(*map(Path, sys.argv[1:]))
