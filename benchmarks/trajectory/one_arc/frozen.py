"""Score Rust on the exact airborne IDs and timestamps of results/real.csv."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .rk4 import case, refine


def run(binary, root, seeds, grounded, split="test"):
    ref = json.loads((Path(root)/f"{split}-reference.json").read_text())
    inputs = {r["id"]: r["input"] for r in map(json.loads, open(Path(root)/f"{split}-inputs.jsonl"))}
    fits = {r["id"]: r for r in map(json.loads, open(seeds))}
    links = {}
    for uid, pair in json.loads(Path(grounded).read_text()).items():
        if uid not in fits:
            continue
        for key, edge, time in [(uid, -1, pair["end"]), (pair["next"], 0, pair["start"])]:
            samples = fits[key]["samples"]
            if not samples or abs(time-samples[edge]["time_s"]) > .2:
                continue
            near = samples[edge]["position_m"][0] < 11.885
            players = [p for p in pair["players"] if (p[0] < 11.885) == near]
            if len(players) == 1:
                links.setdefault(key, []).append(dict(time=time, player=players[0], overhead=False))
    jobs, rows, truth = [], {}, {}
    for old in csv.DictReader(open(Path(__file__).parent/"results/real.csv")):
        if old["group"] != split:
            continue
        uid = old["id"]
        seed, src, r = fits[uid], inputs[uid], ref[uid[:-2]]
        assert seed["method"] == "one_arc_spline" and "bounce_s" not in r
        t = np.array(r["time_s"])
        s, d = seed["samples"], src["detections"]
        mask = ((t >= max(s[0]["time_s"], d[0]["time_s"])-1e-5) &
                (t <= min(s[-1]["time_s"], d[-1]["time_s"])+1e-5))
        t = t[mask]
        xyz = np.asarray(r["xyz_m"])[mask]
        tc = t-t.mean()
        smooth = np.polynomial.polynomial.polyval(tc, np.polynomial.polynomial.polyfit(tc, xyz, 2)).T
        scale = 3.6/np.ptp(t)
        def speed(path):
            return scale*np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        spline = np.array([np.interp(t, [p["time_s"] for p in s], v)
                           for v in np.array([p["position_m"] for p in s]).T]).T
        assert abs(speed(smooth)-float(old["reference"])) < .001
        assert abs(speed(spline)-float(old["spline"])) < .1, (uid, speed(spline), old["spline"])
        contacts = links.get(uid, [])
        rows[uid] = dict(id=uid, reference=speed(smooth), spline=speed(spline),
                         rk45=old["free"], players=len(contacts), bounce=bool(seed["detected_bounce"]))
        truth[uid] = xyz, scale
        flight = case(uid, src, seed, [], t)
        jobs.append(dict(flight, audit_speed=True))
        jobs.append(dict(flight, id=uid+"-pure", disable_clearance=True))
        if contacts:
            jobs.append(case(uid+"-pose", src, seed, contacts, t))
    assert len(rows) == {"test": 80, "validation": 40}[split]
    results = refine(binary, jobs)
    for uid, row in rows.items():
        xyz, scale = truth[uid]
        for arm, key in [("pure", uid+"-pure"), ("free", uid), ("grounded", uid+"-pose" if row["players"] else uid)]:
            result = results[key]
            row[arm+"_reason"] = result.get("reason")
            if "samples" in result:
                path = np.array([p["position_m"] for p in result["samples"]])
                row[arm] = scale*np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
                row[arm+"_rmse"] = np.sqrt(np.mean(np.sum((path-xyz)**2, axis=1)))
                if arm == "free":
                    row["speed_sigma_kmh"] = result["speed_sigma_kmh"]
                    row["regularized_speed_sigma_kmh"] = result["regularized_speed_sigma_kmh"]
                row[arm+"_spin"] = result["spin"]["status"]
    writer = csv.DictWriter(sys.stdout, list(dict.fromkeys(k for row in rows.values() for k in row)),
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows.values())


if __name__ == "__main__":
    run(*sys.argv[1:])
