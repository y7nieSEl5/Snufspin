"""Compare a continuous shot with two ODE shots meeting at a player."""
import argparse
from collections import Counter
import json
from pathlib import Path
from subprocess import Popen, PIPE

import numpy as np

from .benchmark import project, request, view_seed
from .challenge import lines, load, matched


def tracks(samples, fold):
    # Hold out pixels before filtering, proposing events or estimating seeds.
    held = [s for i, s in enumerate(samples) if i % 4 == fold]
    raw = [s for i, s in enumerate(samples) if i % 4 != fold]
    t = np.array([s["time_s"] for s in raw])
    xy = np.array([s["pixel"] for s in raw])
    keep = np.ones(len(t), bool)
    for i in range(1, len(t)-1):
        if t[i+1]-t[i-1] > .09:
            continue
        fraction = (t[i]-t[i-1])/(t[i+1]-t[i-1])
        predicted = xy[i-1]+fraction*(xy[i+1]-xy[i-1])
        if (np.linalg.norm(predicted-xy[i]) > 35
                and np.linalg.norm(xy[i+1]-xy[i-1]) < 80):
            keep[i] = False
    t, xy = t[keep], xy[keep]
    dt = np.diff(t)
    jumps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    cuts = np.flatnonzero((dt > .25) | (jumps > 60+2500*dt))+1
    for indices in np.split(np.arange(len(t)), cuts):
        if len(indices) >= 16:
            yield t[indices], xy[indices], held


def bounce_candidates(t, xy):
    # Estimate a downward-to-upward image turn between training samples.
    turns = []
    for i in range(3, len(t)-1):
        if t[i]-t[i-1] > .225 or t[min(len(t)-1, i+5)]-t[i]<.045:
            continue
        before = slice(max(0, i-5), i)
        after = slice(i, i+5)
        mid = (t[i-1]+t[i])/2
        m, y = np.polyfit(t[before]-mid, xy[before, 1], 1)
        n, z = np.polyfit(t[after]-mid, xy[after, 1], 1)
        if m < 35 or n > -25:
            continue
        crossing = (z-y)/(m-n)
        miss = max(0., abs(crossing)-(t[i]-t[i-1])/2)
        if miss < .035 or t[i]-t[i-1]>.12:
            turns.append((miss+abs(crossing)*.1, i))
    best = []
    for _, i in sorted(turns):
        if all(abs(t[i]-t[j])>.13 for j in best):
            best.append(i)
    return sorted(best)


def case(camera, t, xy, cut):
    rows = [dict(time_s=float(u), pixel=q.tolist(), confidence=1.) for u, q in zip(t, xy)]
    pre, post = rows[:cut], rows[cut:]
    seed = view_seed(camera, pre, post, (t[cut-1]+t[cut])/2)
    return dict(id="candidate", seed=seed, views=[dict(camera=camera, incoming=pre, outgoing=post)])


def held_cost(camera, path, held):
    errors = []
    for point, obs in zip(path, held, strict=True):
        if point is None or any(v is None for v in point) or point[2] < -.05:
            return None
        xyz = np.array(point)
        if np.dot(camera["world_to_camera"][2], xyz-camera["position_m"]) <= .05:
            return None
        errors.append(np.linalg.norm(project(camera, xyz)-obs["pixel"]))
    return dict(loss=float(np.minimum((np.array(errors)/3)**2, 25).sum()),
                support=float(np.mean(np.array(errors)<=8)), errors_px=errors)


def compare(proc, camera, t, xy, held, bounces, candidates):
    """Rank assignments by fit cost, then compare winners on common withheld pixels."""
    times = [p["time_s"] for p in held]
    audit = dict(train=len(t), held_s=times, start_s=t[0], end_s=t[-1],
                 trials=len(candidates), failures=Counter())
    if len(held)<6:
        return dict(audit, reason="few_held")
    singles = []
    # A continuing shot can bounce elsewhere, including between the proposed
    # turns. Give it an additional 100 ms grid and rank by training cost.
    grid = np.searchsorted(t, np.arange(t[0]+.12, t[-1]-.05, .1))
    for cut in sorted(set(bounces).union(i for i in grid if 6<=i<=len(t)-2)):
        fit = request(proc, single=case(camera, t, xy, cut), times=times)
        if "error" in fit:
            audit["failures"]["single_"+fit["error"]] += 1
        else:
            singles.append(fit)
    splits = fit_splits(proc, camera, t, xy, times, bounces, candidates, audit["failures"])
    if not singles or not splits:
        return dict(audit, reason="no_single" if not singles else "no_split")
    single = min(singles, key=lambda x:x["cost"])
    split = min(splits, key=lambda x:x["cost"])
    h = split["hit_s"]
    path = [split["shots"][int(u>=h)]["path"][j] for j, u in enumerate(times)]
    s0 = held_cost(camera, single["shot"]["path"], held)
    s1 = held_cost(camera, path, held)
    if s0 is None or s1 is None:
        return dict(audit, reason="invalid_projection")
    # 23 variables versus 11. Include the same charge in either direction.
    penalty = 12*np.log(len(t))
    gain = s0["loss"]-s1["loss"]-penalty
    audit.update(hit_s=h, gap_m=split["gap_m"], contact_m=split["contact_m"],
                 single=s0, split=s1, gain=gain, penalty=penalty,
                 single_params=single["shot"]["params"],
                 split_params=[s["params"] for s in split["shots"]])
    if min(sum(u<h for u in times), sum(u>=h for u in times))<2:
        return dict(audit, reason="one_sided_holdout")
    if gain>6 and s1["support"]>=.7:
        return dict(audit, reason="split")
    if gain < -6 and single["supported"] and s0["support"]>=.8 and s0["loss"]<=s1["loss"]:
        return dict(audit, reason="merge")
    return dict(audit, reason="ambiguous")


def fit_splits(proc, camera, t, xy, times, bounces, candidates, failures):
    splits = []
    for i, player in candidates:
        a, b = bounces
        shots = [case(camera, t[:i], xy[:i], a), case(camera, t[i:], xy[i:], b-i)]
        fit = request(proc, shots=shots, times=[times, times], rescue=False,
                      player=player, hit_s=(t[i-1]+t[i])/2, radius_s=.12)
        if "error" in fit:
            failures["split_"+fit["error"]] += 1
        else:
            splits.append(fit)
    return splits


def proposals(t, xy, a, b, pose, frames, windows):
    for i in range(a+2, b-5):
        h = (t[i-1]+t[i])/2
        if t[i-1]-t[a]<.045 or t[b-1]-t[i]<.1 or t[i]-t[i-1]>.24:
            continue
        if not any(lo<h<hi or abs(h-lo)<.1 for lo, hi in windows):
            continue
        frame = pose["frames"][np.argmin(abs(frames-h))]
        for side in ("near", "far"):
            for p in frame[side]:
                if p["x_m"] is None or not p["box_xyxy_px"]:
                    continue
                x, y, u, v = p["box_xyxy_px"]
                if np.linalg.norm((xy[i-1]+xy[i])/2-[(x+u)/2, (y+v)/2]) < 1.55*(v-y):
                    yield i, [p["x_m"], p["y_m"]]


def scan(proc, track, pose, windows, fold, center=None):
    frames = np.array(pose["timestamps_s"])
    for t, xy, held in tracks(track["samples"], fold):
        turns = bounce_candidates(t, xy)
        for a, b in zip(turns, turns[1:]):
            if not .25<t[b]-t[a]<2.5:
                continue
            lo = np.searchsorted(t, t[a-1]-.45)
            hi = np.searchsorted(t, t[b]+.27, side="right")
            if a-lo<6 or hi-b<2:
                continue
            options = list(proposals(t, xy, a, b, pose, frames, windows))
            if not options:
                continue
            if center is not None:
                options = [(i, p) for i, p in options if abs((t[i-1]+t[i])/2-center)<=.08]
                if not options:
                    continue
                candidates = fit_splits(proc, track["camera"], t[lo:hi], xy[lo:hi], [],
                                        (a-lo, b-lo), [(i-lo,p) for i,p in options], Counter())
                for fit in candidates:
                    if abs(fit["hit_s"]-center)<=.08:
                        yield dict(fit, turns_s=[t[a], t[b]])
                continue
            withheld = [q for q in held if t[lo]<=q["time_s"]<=t[hi-1]]
            result = compare(proc, track["camera"], t[lo:hi], xy[lo:hi], withheld,
                             (a-lo, b-lo), [(i-lo,p) for i,p in options])
            yield dict(result, turns_s=[t[a], t[b]])


def edits(rows, windows):
    base = [a for a, _ in windows]
    added, removed = [], []
    for r in sorted(rows, key=lambda r: -abs(r.get("gain", 0))):
        if r["reason"] not in ("split", "merge"):
            continue
        h = r["hit_s"]
        inside = [s for s in base if r["start_s"]<s<r["end_s"]]
        if (r["reason"]=="split" and not inside and any(a<h<b for a,b in windows)
                and all(abs(h-s)>.25 for s in base+added)):
            added.append(h)
        if r["reason"]=="merge" and len(inside)==1 and abs(h-inside[0])<.1 and inside[0] not in removed:
            removed.append(inside[0])
    return added, removed


def decode(proc, track, pose, windows, folds=range(4)):
    base = [a for a, _ in windows]
    decisions = []
    for fold in folds:
        rows = list(scan(proc, track, pose, windows, fold))
        added, removed = edits(rows, windows)
        decisions.append(dict(fold=fold, added=added, removed=removed, rows=rows))
    added, removed, groups = [], [], []
    if len(decisions)==1:
        added, removed = decisions[0]["added"], decisions[0]["removed"]
    else:
        # Group only edits already supported by held-out comparisons.
        # A full-data fit refines timing and parameters but cannot propose a hit.
        pending = sorted((h, d["fold"]) for d in decisions for h in d["added"])
        while pending:
            votes = [p for p in pending if p[0]-pending[0][0]<=.16]
            pending = pending[len(votes):]
            center = float(np.median([h for h, _ in votes]))
            event = dict(votes=votes, center=center)
            groups.append(event)
            if len({i for _,i in votes})<2:
                event["reason"] = "insufficient_votes"
                continue
            fits = list(scan(proc, track, pose, windows, None, center))
            fits = [f for f in fits if any(a<f["hit_s"]<b for a,b in windows)
                    and all(abs(f["hit_s"]-t)>.25 for t in base+added)]
            if not fits:
                event["reason"] = "no_refit"
                continue
            # Compare costs only inside the same turn pair.
            turns = min((f["turns_s"] for f in fits),
                        key=lambda ts:abs(sum(ts)/2-center))
            best = min((f for f in fits if f["turns_s"]==turns), key=lambda f:f["cost"])
            event.update(reason="split", refit=best)
            added.append(best["hit_s"])
        removed = [t for t in base if sum(t in d["removed"] for d in decisions)>=2]
    return dict(base=base, added=added, removed=removed, groups=groups, folds=decisions,
                revised=sorted([t for t in base if t not in removed]+added))


def replay(proc, root, review, key, folds):
    track = next(r for r in lines(root/f"verify-{key}/tracks.jsonl") if r["id"].endswith("_branch"))
    pose = load(review/f"players/{key}/players.json")
    folder = root/"final-branch"/key
    physics = {r["id"]:r for r in lines(folder/"physics.jsonl")}
    durations = {r["id"]:r["input"]["duration_s"] for r in lines(folder/"shots.jsonl")}
    windows = [(h["time_s"], h["time_s"]+durations[h["id"]])
               for h in next(lines(folder/"events.jsonl"))["hits"]
               if not (physics[h["id"]].get("classification") or {}).get("review_only")]
    return decode(proc, track, pose, windows, folds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("spacing", type=Path, nargs="?")
    parser.add_argument("review", type=Path, nargs="?")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--fold", type=int, choices=range(4))
    parser.add_argument("--binary", default="rust/shot-model/target/release/snufspin-shot")
    parser.add_argument("--output", type=Path, default=Path("segmentation.json"))
    args = parser.parse_args()
    folds = range(4) if args.fold is None else [args.fold]
    if args.input:
        data = load(args.input)
        with Popen([args.binary, "rally"], text=True, stdin=PIPE, stdout=PIPE) as proc:
            result = decode(proc, data["track"], data["pose"], data["windows"], folds)
            proc.stdin.close()
        args.output.write_text(json.dumps(result, allow_nan=False))
        raise SystemExit
    if not args.spacing or not args.review:
        parser.error("provide spacing and review directories or --input")
    report = {}
    with Popen([args.binary, "rally"], text=True, stdin=PIPE, stdout=PIPE) as proc:
        for k in ("mar4", "mar9", "oct2"):
            r = replay(proc, args.spacing, args.review, k, folds)
            report[k] = r
            print(k, Counter(x["reason"] for d in r["folds"] for x in d["rows"]), r["added"], r["removed"])
            args.output.write_text(json.dumps(report, allow_nan=False))
        proc.stdin.close()
    refs = load(args.spacing.parent/"refs.json")
    for policy in ("base", "revised"):
        print(policy, sum(len(r[policy]) for r in report.values()),
              [sum(len(matched(r[policy], refs[k]["truth"], tol)) for k,r in report.items())
               for tol in (.1, .05)])
