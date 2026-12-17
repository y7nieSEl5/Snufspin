"""Repeat phase fitting with identical random draws for the bounce ablation."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from phase_eval import variants
from phase_fit import attach, fit
from phase_model import phases
from phase_replay import GROUPS, dataset
from sequence_eval import valid
from timing_replay import score
from train_contact_timing import EARLY


def replay(root, dest):
    _, rows = dataset(root)
    attach(rows, dest)
    results = {}
    for seed in (731, 732, 733):
        for impostors in (True, False):
            name = f"{seed}-" + ("augmented" if impostors else "control")
            results[name] = {"development": Counter(), "september": Counter()}
            for group, keys in GROUPS.items():
                net = fit(rows, [k for k in EARLY if k not in keys], seed, impostors)
                for k in keys:
                    r = rows[k]
                    with np.load(dest / f"{k}-views.npz") as f:
                        d = dict(f)
                    for source in ("base", "gap", "restart"):
                        d[source + "_phase"] = phases(net, d[source + "_features"])
                    calls = dict(variants(d))["full"]
                    m = score(r["truth"], [t for t, _ in calls if valid(r, t)], r["live_s"])
                    if seed == 731 and impostors:
                        ref = json.loads((dest / "phase-results.json").read_text())
                        section = "september" if group == "september" else "development"
                        if any(ref[section]["clips"][k]["full"][j] != v for j, v in m.items()):
                            raise ValueError("Reference replay changed")
                    results[name]["september" if group == "september" else "development"].update(m)
            print(name, results[name], flush=True)
    (dest / "phase-sensitivity.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    replay(*map(Path, sys.argv[1:]))
