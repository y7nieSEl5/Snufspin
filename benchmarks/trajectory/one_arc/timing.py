"""Compare combined endpoint fits on the same simulated, jittered contacts."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from .rk4 import case, refine
from .simulated import generate, predict


def run(binary, root, model, previous):
    cameras = [c for day in json.loads((Path(root)/"audit.json").read_text()).values()
               for c in day["cameras"]]
    cases = list(generate(cameras))
    fits = predict([(r[0], r[1]) for r in cases], binary, model, "timing", one_arc_seed=True)
    jobs = []
    for uid, src, contacts, t, _, _ in cases:
        points = [dict(time=c.time, player=c.player, overhead=False,
                       neighbor=c.neighbor[0].tolist() if c.neighbor else None,
                       neighbor_velocity=c.neighbor[1].tolist() if c.neighbor else None)
                  for c in contacts if not c.net]
        net = next((c.time for c in contacts if c.net), None)
        jobs.append(case(uid, src, fits[uid], points, t, net))
    old = {r["id"]: r for r in csv.DictReader(open(Path(__file__).parent/"results/sim.csv"))}
    runs = [refine(previous, jobs), refine(binary, [dict(job, fixed_times=True) for job in jobs]),
            refine(binary, jobs)]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["id", "reference", "scipy", "fixed", "locked", "merged", "merged_reason"])
    for uid, _, _, t, xyz, _ in cases:
        seed = fits[uid]["samples"]
        mask = (t >= seed[0]["time_s"]-1e-5) & (t <= seed[-1]["time_s"]+1e-5)
        t = t[mask]
        tc = t-t.mean()
        smooth = np.polynomial.polynomial.polyval(tc, np.polynomial.polynomial.polyfit(tc, xyz[mask], 2)).T
        def speed(path):
            return 3.6*np.linalg.norm(np.diff(path, axis=0), axis=1).sum()/np.ptp(t)
        assert abs(speed(smooth)-float(old[uid]["reference"])) < .001
        values = []
        for results in runs:
            samples = results[uid].get("samples")
            values.append(speed(np.array([p["position_m"] for p in samples])[mask]) if samples else None)
        writer.writerow([uid, speed(smooth), old[uid]["combined"], *values,
                         runs[-1][uid].get("reason")])


if __name__ == "__main__":
    run(*sys.argv[1:])
