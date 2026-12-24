"""Compare spline and spin-aware one-arc fits over identical observed intervals."""
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .fit import Contact, NET, shared, solve


def evaluate(job):
    uid, inputs, seed, contacts, times, xyz, group = job
    detections = inputs["detections"]
    times = np.asarray(times)
    s = seed["samples"]
    if not s or not detections:
        return
    t = np.array([p["time_s"] for p in s])
    valid = ((times >= max(t[0], detections[0]["time_s"])-1e-5) &
             (times <= min(t[-1], detections[-1]["time_s"])+1e-5))
    times = times[valid]
    if len(times) < 8 or np.ptp(times) < (.12 if group in ("volley", "net") else .25):
        return
    xyz = np.asarray(xyz)[valid]
    tc = times-times.mean()
    smooth = np.polynomial.polynomial.polyval(tc, np.polynomial.polynomial.polyfit(tc, xyz, 2)).T

    def speed(path):
        return 3.6*np.linalg.norm(np.diff(path, axis=0), axis=1).sum()/np.ptp(times)

    row = dict(id=uid, group=group, reference=speed(smooth),
               players=sum(c.player is not None for c in contacts),
               neighbors=sum(c.neighbor is not None for c in contacts),
               net=any(c.net for c in contacts))

    def score(name, path):
        row[name] = speed(path)
        row[name+"_rmse"] = np.sqrt(np.mean(np.sum((xyz-path)**2, axis=1)))

    score("spline", np.array([np.interp(times, t, v) for v in np.array(
        [p["position_m"] for p in s]).T]).T)
    arms = dict(free=[], players_only=[Contact(c.time, player=c.player) for c in contacts
                                      if c.player is not None],
                adjacent=[Contact(c.time, neighbor=c.neighbor) for c in contacts
                          if c.neighbor is not None],
                plane=[c for c in contacts if c.net], combined=contacts)
    for name, constraints in arms.items():
        if name != "free" and not constraints:
            continue
        solution = solve(inputs["camera"], detections, seed, constraints)
        if solution is not None:
            score(name, solution(times))
    return row


def real(root):
    pairs = json.loads(Path("contacts.json").read_text())
    for split in ["validation", "test"]:
        refs = json.loads((root/f"{split}-reference.json").read_text())
        fits = {r["id"]: r for r in map(json.loads, open(split+".jsonl"))}
        links = {}
        for a, link in pairs.items():
            if a not in fits:
                continue
            b = link["next"]
            for uid, other, before in [(a, b, False), (b, a, True)]:
                if fits[uid]["method"] != "one_arc_spline":
                    continue
                t, adjacent = (link["start"], link["end"]) if before else (link["end"], link["start"])
                samples = fits[uid]["samples"]
                edge = samples[0 if before else -1]
                if abs(t-edge["time_s"]) > .2:
                    continue
                neighbor = shared(fits[other], adjacent, before)
                side = edge["position_m"][0] < NET
                players = [xy for xy in link["players"] if (xy[0] < NET) == side]
                player = tuple(players[0]) if len(players) == 1 else None
                if player is not None or neighbor is not None:
                    links.setdefault(uid, []).append(Contact(t, player, neighbor))
        with open(root/f"{split}-inputs.jsonl") as stream:
            for r in map(json.loads, stream):
                uid = r["id"]
                ref = refs[uid[:-2]]
                if "bounce_s" in ref or fits[uid]["method"] != "one_arc_spline":
                    continue
                yield uid, r["input"], fits[uid], links.get(uid, []), ref["time_s"], ref["xyz_m"], split


def run(jobs, output):
    with Pool(8) as pool:
        rows = [r for r in pool.map(evaluate, jobs) if r]
    with open(output, "w") as stream:
        writer = csv.DictWriter(stream, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for group in sorted({r["group"] for r in rows}):
        data = [r for r in rows if r["group"] == group]
        print(group, len(data))
        for name in ("free", "players_only", "adjacent", "plane", "combined"):
            eligible = [r for r in data if dict(free=True, players_only=r["players"],
                        adjacent=r["neighbors"], plane=r["net"],
                        combined=r["net"] or r["players"] or r["neighbors"])[name]]
            keep = [r for r in eligible if name in r]
            if eligible:
                print(name, len(keep), "/", len(eligible), end=" ")
            if keep:
                for k in ("spline", name):
                    err = [abs(r[k]-r["reference"]) for r in keep]
                    print(k, np.round([np.median(err), np.percentile(err, 90),
                                       np.median([r[k+"_rmse"] for r in keep])], 2), end=" ")
            if eligible:
                print()


if __name__ == "__main__":
    import sys
    run(list(real(Path(sys.argv[1]))), "real.csv")
