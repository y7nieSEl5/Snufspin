"""Build a Rust flight from a frozen Stage 2 prediction."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def case(uid, src, seed, contacts, times, net=None, sweep=None):
    samples = seed["samples"]
    t = np.array([p["time_s"] for p in samples])
    if len(t) < 4 or np.ptp(t) < .1:
        return None
    epoch = min([src["detections"][0]["time_s"]] + [c["time"] for c in contacts])
    p, v, _ = np.polynomial.polynomial.polyfit(t-epoch, [s["position_m"] for s in samples], 2)
    return dict(id=uid, camera=src["camera"], detections=src["detections"],
                epoch=epoch, initial=np.r_[p, v, seed["neural_spin_rad_s"]].tolist(),
                midpoint=seed.get("midpoint"), contacts=contacts, times=list(times),
                net=net, sweep=sweep)


def refine(binary, cases):
    with TemporaryDirectory() as tmp:
        src, dest = Path(tmp)/"cases.json", Path(tmp)/"fits.json"
        src.write_text(json.dumps(cases, allow_nan=False))
        subprocess.run([binary, "refine-one-arc-ode", src, dest], check=True)
        return {r["id"]: r for r in json.loads(dest.read_text())}
