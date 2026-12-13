"""Rerank WASB blobs with frozen, shot-local predictions. No labels in selection."""
import argparse
import bisect
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
import subprocess

from frame_score import score
from score import read_rows, index


def distinct(blobs, size):
    # Collapse repeated observations of one blob from overlapping detector windows.
    result = []
    for x, y, s in sorted(blobs, key=lambda b: -b[2]):
        if 0 <= x < size[0] and 0 <= y < size[1] and all(
                math.dist((x, y), p[:2]) >= 8 for p in result):
            result.append([x, y, s])
    return result


def project(camera, position):
    d = [x-y for x, y in zip(position, camera["position_m"])]
    x, y, z = [sum(a*b for a, b in zip(row, d)) for row in camera["world_to_camera"]]
    if z <= 0:
        return None
    return [a*f/z+c for a, f, c in zip((x, y), camera["focal_px"], camera["principal_px"])]


def motion(left, right, t):
    # Robust pairwise interpolation, with two measured points on either side.
    if min(len(left), len(right)) < 2:
        return None
    pairs = [(a, b) for a in left[-3:] for b in right[:3]
             if t-a["time_s"] <= .10 and b["time_s"]-t <= .10]
    if len({a["time_s"] for a, _ in pairs}) < 2 or len({b["time_s"] for _, b in pairs}) < 2:
        return None
    def interpolate(a, b, axis):
        u = (t-a["time_s"])/(b["time_s"]-a["time_s"])
        return (1-u)*a["pixel"][axis] + u*b["pixel"][axis]
    return [median(interpolate(a, b, j) for a, b in pairs) for j in range(2)]


def choose(blobs, current, prediction):
    if prediction is None or not blobs:
        return None
    # Pixel distance plus a small penalty for weak visual support.
    best = min(blobs, key=lambda p: math.dist(p[:2], prediction) + 2*math.log(blobs[0][2]/p[2]))
    error = math.dist(best[:2], prediction)
    if error > 8:
        return None
    if current is not None and math.dist(current, prediction) < error + 10:
        return None
    return best[:2]


def write(path, rows):
    with path.open("x") as out:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=out)


def fit(args, name, shots):
    if not shots:
        return {}
    src, dst = (args.output / f"{name}-{part}.jsonl" for part in ("inputs", "fits"))
    write(src, shots)
    subprocess.run([args.binary, "--gpu", str(args.gpu), "infer-real-physics",
                    args.checkpoint, src, dst], check=True)
    return index(read_rows(dst))


def queries(shot, start, times, blobs, stats, *, check_single=False):
    data = shot["input"]
    ds = data["detections"]
    local = [d["time_s"] for d in ds]
    begin = bisect.bisect_left(times, start + local[0] - .0001)
    end = bisect.bisect_right(times, start + local[-1] + .0001)
    for f in range(begin, end):
        t = times[f]-start
        i = bisect.bisect_left(local, t-.0001)
        present = i < len(ds) and abs(local[i]-t) < .0001
        current = ds[i]["pixel"] if present else None
        candidates = distinct(blobs[f], data["camera"]["image_size_px"])
        if present:
            stats["observations"] += 1
            if not any(math.dist(current, p[:2]) < .01 for p in blobs[f]):
                raise ValueError(f"Unmatched observation {shot['id']} frame {f}")
            if not check_single and not any(math.dist(current, p[:2]) >= 8 for p in candidates):
                continue
            t = local[i]
            stats["with_alternative"] += 1
        elif not candidates:
            continue
        else:
            stats["omitted_with_blob"] += 1
        if t <= .04 or t >= data["duration_s"]-.04 or len(ds)-int(present) < 6:
            continue
        left, right = ds[:i], ds[i+int(present):]
        if not left or not right or right[0]["time_s"]-left[-1]["time_s"] > .15:
            continue
        # Remove the candidate before computing either prediction.
        query = dict(id=f"{shot['id']}:{f}", input=dict(data, detections=left+right,
                     score_frames=[dict(frame=f, time_s=t)]))
        yield query, (shot["id"], t, current, candidates, motion(left, right, t))


def evaluate(args):
    refs = index(read_rows(args.reference))
    shots = index(read_rows(args.baseline / "shots.jsonl"))
    baseline = index(read_rows(args.baseline / "physics.jsonl"))
    requests, meta, stats = [], {}, Counter()
    for row in read_rows(args.baseline / "events.jsonl"):
        ref = refs[row["id"]]
        if not any(h["id"] in shots for h in row["hits"]):
            continue
        store = json.loads((args.cache / (row["id"]+".json")).read_text())
        if store["video_sha256"] != ref["video_sha256"]:
            raise ValueError("Candidate video mismatch")
        for h in row["hits"]:
            if h["id"] not in shots:
                continue
            for q, details in queries(shots[h["id"]], h["time_s"], ref["frame_times_s"],
                                      store["blobs"], stats):
                requests.append(q)
                meta[q["id"]] = details
    args.output.mkdir()
    fits = fit(args, "heldout", requests)
    edits = {"motion": {}, "physics": {}, "recovery": {}}
    for ident, (key, t, pixel, blobs, estimate) in meta.items():
        fit_row = fits[ident]
        samples = fit_row["samples"]
        xy = project(shots[key]["input"]["camera"], samples[0]["position_m"]) if samples else None
        stats["supported_swap" if pixel else "supported_gap"] += int(xy is not None)
        for mode in edits:
            if pixel is None and mode != "recovery":
                continue
            new = choose(blobs, pixel, estimate if mode == "motion" else xy)
            if new is not None:
                edits[mode].setdefault(key, {})[t] = new
                stats[mode + ("_swaps" if pixel else "_added")] += 1
    changes = []
    for mode, by_shot in edits.items():
        for key, patch in by_shot.items():
            data = shots[key]["input"]
            points = {d["time_s"]: d["pixel"] for d in data["detections"]}
            points.update(patch)
            ds = [dict(time_s=t, pixel=p) for t, p in sorted(points.items())]
            changes.append(dict(id=mode+":"+key, input=dict(data, detections=ds)))
    results = fit(args, "changed", changes)
    report = {"inventory": dict(stats)}
    for mode, patches in {"baseline": {}, **edits}.items():
        rows = baseline.copy()
        for key in patches:
            rows[key] = dict(results[mode+":"+key], id=key)
        path = args.output / (mode+".jsonl")
        write(path, rows.values())
        # Remove direct event bounces so scoring uses only the reconstructor.
        directory = args.output / mode
        directory.mkdir()
        write(directory / "events.jsonl", ({k:v for k,v in row.items() if k != "bounces"}
              for row in read_rows(args.baseline / "events.jsonl")))
        write(directory / "shots.jsonl", shots.values())
        metrics = score(args.reference, directory, path)["aggregate"]
        report[mode] = dict(changed_shots=len(patches), bounce=metrics["bounce"],
                            methods=metrics["methods"], matched=metrics["matched_methods"],
                            transitions=dict(Counter(baseline[k]["method"]+"->"+rows[k]["method"]
                                                     for k in patches)))
    (args.output/"report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(args.output, stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "checkpoint", "reference", "baseline", "cache", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--gpu", type=int, default=1)
    evaluate(parser.parse_args())
