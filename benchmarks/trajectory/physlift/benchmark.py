"""Matched pair experiments A-C. Run from the isolated archive root."""
import argparse
from collections import Counter
import json
from pathlib import Path
from subprocess import Popen, PIPE

import numpy as np

from benchmarks.trajectory.two_arc.ode_benchmark import project, view_seed


def request(proc, **row):
    print(json.dumps(row, allow_nan=False), file=proc.stdin, flush=True)
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f"solver exited {proc.poll()}")
    return json.loads(line)


def simulation(proc, camera, count, rng):
    def path(params, ts):
        return np.array(request(proc, simulate=params, times=ts)["path"])

    for i in range(count):
        sign = (-1)**i
        hit = rng.uniform(.31, .47)
        duration = rng.uniform(.75, .97)
        vx = rng.uniform(14, 19)
        vz = rng.uniform(4.7, 6.1)
        left = [0., 11.885+sign*7, rng.uniform(4, 7), sign*vx, rng.uniform(-2, 2),
                -vz, .72*vx, 0., .74*vz, rng.uniform(-60, 150), rng.normal(0, 30)]
        end = path(left, [hit])[0]
        right = [hit+duration, 0., 0., -sign*rng.uniform(15, 18), rng.uniform(-2, 2),
                 -6., 12., 0., 4., rng.uniform(-60, 150), rng.normal(0, 30)]
        # Solve for vertical velocity, then translate horizontally (ODE is invariant).
        lo, hi = -15., -.35
        for _ in range(30):
            right[5] = (lo+hi)/2
            start = path(right, [hit])[0]
            if start[2] > end[2]:
                lo = right[5]
            else:
                hi = right[5]
        right[1:3] = (end-start)[:2].tolist()
        right[8] = -.74*right[5]
        assert np.linalg.norm(path(right, [hit])[0]-end) < 1e-6
        data = []
        for p, begin, finish in [(left, -.61, hit-.055), (right, hit+.055, right[0]+.36)]:
            ts = np.arange(begin, finish, 1/60).tolist()
            xyz = path(p, ts)
            pixels = np.array([project(camera, x) for x in xyz])+rng.normal(0, 2, (len(ts), 2))
            obs = [dict(time_s=t, pixel=q.tolist(), confidence=.95) for t, q in zip(ts, pixels)
                   if np.all((q >= 0) & (q < camera['image_size_px']))]
            data.append((obs, p[0], ts, xyz, p))
        yield f"sim-{i}", camera, hit, data


def stereo(root):
    for split in ("validation", "test"):
        refs = json.loads((root/f"{split}-reference.json").read_text())
        cases = {c["id"]: c for c in json.loads((root/f"{split}-joint.json").read_text())}
        rows = sorted(refs.values(), key=lambda r: (r["day"], r["west_start_s"]))
        for a, b in zip(rows, rows[1:]):
            if (a["day"], a["window"]) != (b["day"], b["window"]):
                continue
            shift = b["west_start_s"]-a["west_start_s"]
            if shift > 2.7 or any(r["id"] not in cases for r in (a, b)):
                continue
            # No hit labels in these crops. Estimate a proxy from the opposing
            # horizontal stereo tracks. Never pass stereo positions as fit seeds.
            lines = []
            for r, offset, post in [(a, 0, True), (b, shift, False)]:
                t = np.array(r["time_s"])
                mask = t > r["bounce_s"] if post else t < r["bounce_s"]
                lines.append(np.polyfit(t[mask]+offset, np.array(r["xyz_m"])[mask, 0], 1))
            m, c = lines[0]-lines[1]
            if lines[0][0]*lines[1][0] >= 0 or abs(m) < 10:
                continue
            hit = -c/m
            if not a["time_s"][-1] <= hit <= shift+b["time_s"][0]:
                continue
            for j in range(2):
                data = []
                for r, offset in [(a, 0), (b, shift)]:
                    view = cases[r["id"]]["views"][j]
                    obs = [dict(q, time_s=q["time_s"]+offset)
                           for q in view["incoming"]+view["outgoing"]]
                    truth = [r["bounce_s"]+offset, *r["contact_m"][:2], offset]
                    data.append((obs, truth[0], (np.array(r["time_s"])+offset).tolist(),
                                 np.array(r["xyz_m"]), truth))
                assert view["camera"] == cases[a["id"]]["views"][j]["camera"]
                yield f"{split}/{a['id']}/{b['id']}/{j}", view["camera"], hit, data


def prepare(camera, data, arm):
    shots = []
    for i, (obs, bounce, *_) in enumerate(data):
        gap = .075 if i == 0 and arm.startswith("B") else 0
        pre = [q for q in obs if q["time_s"] < bounce-gap]
        post = [q for q in obs if q["time_s"] >= bounce+gap]
        if i == 0 and arm.startswith("B2"):
            post = post[:1]+post[min(4, len(post)-1):][:1] if len(post)>=2 else post
        if len(pre) < 6 or len(post) < 2:
            return None
        mid = (pre[-1]["time_s"]+post[0]["time_s"])/2
        seed = view_seed(camera, pre, post, mid)
        shots.append(dict(id=str(i), seed=seed, views=[dict(camera=camera, incoming=pre, outgoing=post)]))
    return shots


def metrics(fit, ref, camera):
    if "error" in fit:
        return None
    _, bounce, ts, xyz, truth = ref
    path = np.array(fit["path"])
    ray = xyz-camera["position_m"]
    ray /= np.linalg.norm(ray, axis=1)[:, None]
    p = fit["params"]
    pre = np.array(ts) < bounce
    def speed(x):
        return np.linalg.norm(np.diff(x, axis=0), axis=1).sum()/np.ptp(np.array(ts)[pre])
    # Smooth stereo before taking differences.
    t = np.array(ts)[pre]
    target = np.vander(t, 3) @ np.polyfit(t, xyz[pre], 2) if len(truth)==4 else xyz[pre]
    result = dict(landing_m=np.linalg.norm(np.subtract(p[1:3], truth[1:3])),
                  depth_m=np.mean(abs(((path-xyz)*ray).sum(axis=1))),
                  rmse_m=np.sqrt(np.mean(np.sum((path-xyz)**2, axis=1))),
                  speed_kmh=3.6*abs(speed(path[pre])-speed(target)))
    if len(truth)>4:
        result["spin_rpm"] = abs(p[9]-truth[9])*30/np.pi
    return result


def anchor(shots, key, predictions, data):
    # Frozen single-view Stage 2 replay, never used in masked trials.
    split, a, b, view = key.split("/")
    for shot, name, d in zip(shots, (a, b), data):
        fit = predictions[split][name+"-"+("W", "E")[int(view)]]
        if fit["method"] != "two_arc_ode":
            return False
        pre = shot["views"][0]["incoming"]
        # Both the saved prediction and current case have crop-relative clocks
        # once the right-hand shift is removed by the caller.
        mid = (pre[0]["time_s"]+pre[-1]["time_s"])/2 - d[4][3]
        times = [s["time_s"] for s in fit["samples"]]
        if not times or not min(times) <= mid <= max(times):
            return False
        xyz = [np.interp(mid, times, x) for x in zip(*(s["position_m"] for s in fit["samples"]))]
        shot["seed"]["depth_m"] = float(np.linalg.norm(np.subtract(xyz, shot["views"][0]["camera"]["position_m"])))
    return True


def evaluate(proc, records, predictions=None):
    for index, (key, cam, hit, data) in enumerate(records):
        for arm in (("A", "T") if predictions else ("A", "B", "B2", "C", "T", "B2T")):
            shots = prepare(cam, data, arm)
            row = dict(key=key, arm=arm)
            if shots is None:
                yield dict(row, error="short_crop")
                continue
            if predictions:
                if not anchor(shots, key, predictions, data):
                    yield dict(row, error="no_anchor")
                    continue
            t = hit + (.04*(-1)**(index//2) if arm=="C" else 0)
            result = request(proc, shots=shots, times=[d[2] for d in data], hit_s=t,
                             radius_s={"C": .08, "T": .16, "B2T": .16}.get(arm, 0), rescue=arm.startswith("B2"))
            joint = result["joint"]
            def score(shots):
                return [metrics(s, d, cam) for s, d in zip(shots, data)]
            row["base"] = score(result["independent"])
            if result["control"] is not None:
                row["control"] = metrics(result["control"], data[0], cam)
            if "error" in joint:
                row["error"] = joint["error"]
            else:
                row.update(new=score(joint["shots"]), gap=joint["gap_m"],
                           timing_ms=abs(joint["hit_s"]-hit)*1000)
            yield row


def summary(rows):
    for arm in ("A", "B", "B2", "C", "T", "B2T"):
        group = [r for r in rows if r["arm"]==arm]
        if not group:
            continue
        ok = [r for r in group if "new" in r]
        print(arm, len(ok), "/", len(group), Counter(r["error"] for r in group if "error" in r),
              "base pairs", sum(all(r.get("base", [None])) for r in group))
        if not ok:
            continue
        if arm.startswith("B2"):
            common = [r for r in ok if r.get("control")]
            print("sparse independent", sum(bool(r.get("control")) for r in group),
                  "common", len(common))
            if common:
                for metric in common[0]["control"]:
                    print(metric, np.median([r["control"][metric] for r in common]),
                          "=>", np.median([r["new"][0][metric] for r in common]))
        for i in (0, 1):
            paired = [r for r in ok if r["base"][i]]
            def med(which, subset):
                return {k:round(float(np.median([r[which][i][k] for r in subset])), 4)
                        for k in subset[0][which][i]} if subset else {}
            print(i, med("base", paired), "=>", med("new", ok))
            print("worse >10cm", sum(r["new"][i]["rmse_m"]-r["base"][i]["rmse_m"]>.1 for r in paired))
        if arm in ("C", "T"):
            print("timing ms", np.median([r["timing_ms"] for r in ok]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stereo", type=Path)
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--binary", default="rust/shot-model/target/release/snufspin-shot")
    args = parser.parse_args()
    real = list(stereo(args.stereo))
    with Popen([args.binary, "rally"], text=True, stdin=PIPE, stdout=PIPE) as proc:
        for name, records in [("synthetic", simulation(proc, real[0][1], args.count, np.random.default_rng(731))),
                              ("stereo", real)]:
            rows = list(evaluate(proc, records))
            Path(name+".json").write_text(json.dumps(rows, allow_nan=False))
            print(name)
            summary(rows)
        if args.anchors:
            predictions = {}
            for split in ("validation", "test"):
                with (args.anchors/f"{split}-predictions.jsonl").open() as f:
                    predictions[split] = {r["id"]:r for r in map(json.loads, f)}
            rows = list(evaluate(proc, real, predictions))
            Path("anchored.json").write_text(json.dumps(rows, allow_nan=False))
            print("anchored")
            summary(rows)
        proc.stdin.close()
