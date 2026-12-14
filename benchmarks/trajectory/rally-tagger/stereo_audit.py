"""Development-only stereo bottleneck audit. Keep all estimates off the inference path."""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

from gap_views import rays
from reproject import project, write
from score import read_rows
from stereo_batch import OUT, PAIRS
from stereo_check import intersect
from track_paths import associate


def load(path):
    return json.loads(path.read_text())


def view(row, cache):
    data = load(cache)
    if row["video_sha256"] != data["video_sha256"] or len(data["blobs"]) != len(
        row["frame_times_s"]
    ):
        raise ValueError("Camera clock or video mismatch")
    return row, data


def primary(key):
    if key not in PAIRS:
        raise ValueError("Unexpected development view")
    cache = Path("../contacts" if key == "train3" else "../weak") / f"{key}.json"
    track = load(Path("../abcd") / key / "track.json")
    cam = load(Path("../auto-paint") / f"{key}.json")["camera"]
    row, data = view(
        {
            "id": key,
            "camera": cam,
            "video_sha256": track["video_sha256"],
            "frame_times_s": track["timestamps_s"],
        },
        cache,
    )
    path = associate(
        row["frame_times_s"],
        data["blobs"],
        {int(i): p for i, p in data["selected"].items()},
        cam["image_size_px"],
    )
    return replace(row, path), data


def replace(row, path):
    return dict(
        row, samples=[{"time_s": row["frame_times_s"][i], "pixel": path[i]} for i in sorted(path)]
    )


def path_for(row):
    times = {t: i for i, t in enumerate(row["frame_times_s"])}
    return {times[s["time_s"]]: s["pixel"] for s in row["samples"]}


def sync(a, b):
    """Independent first/second half estimates. Return diagnostics even for rejected pairs."""

    def weights(dt):
        t, _, error = intersect(a, b, dt)
        w = np.exp(-0.5 * (error / 0.08) ** 2)
        return np.bincount(np.clip((t / 30).astype(int), 0, 5), weights=w, minlength=6)

    grid = np.arange(-480, 481) / 60.0
    blocks = np.asarray([weights(dt) for dt in grid])
    values = blocks.reshape(len(grid), 2, 3).sum(2)
    coarse = grid[values.argmax(0)]
    # Refine a common lag after checking the two blocks separately.
    local = grid[values.sum(1).argmax()] + np.arange(-16, 17) * 0.001
    lag = float(max(local, key=lambda t: sum(weights(t))))
    ratio = values.max(0) / np.maximum(1.0, np.median(values, axis=0))
    accepted = abs(coarse[0] - coarse[1]) <= 0.034 and ratio.min() > 3 and values.max(0).min() >= 20
    # When one half lacks play, retain only independently aligned 30s blocks.
    active = list(range(6)) if accepted else []
    if not accepted:
        peaks = grid[blocks.argmax(0)]
        valid = (blocks.max(0) >= 25) & (
            blocks.max(0) > 3 * np.maximum(1, np.median(blocks, axis=0))
        )
        active = np.flatnonzero(valid & (abs(peaks - lag) <= 0.034)).tolist()
        if len(active) < 2:
            active = []
    return {
        "active": active,
        "lag": lag,
        "blocks": coarse.tolist(),
        "ratio": ratio.round(2).tolist(),
        "support": values.max(0).round(1).tolist(),
        "accepted": bool(active),
    }


def positions(points, times, exclude):
    """Local quadratic. The target frame and adjacent tick are withheld in two-view mode."""
    ts, xyz, err = points
    valid = err < 0.15
    ts = ts[valid]
    xyz = xyz[valid]
    result = {}
    lo, hi = np.searchsorted(ts, [times - 0.15, times + 0.15])
    for i in np.flatnonzero(hi - lo >= 7):
        a, b = lo[i], hi[i]
        dt = ts[a:b] - times[i]
        mask = abs(dt) > 0.024 if exclude else np.ones(len(dt), bool)
        dt = dt[mask]
        if len(dt) < 7 or dt[1] >= 0 or dt[-2] <= 0 or np.ptp(dt) < 0.18:
            continue
        design = np.column_stack((np.ones(len(dt)), dt, dt**2))
        p = xyz[a:b][mask]
        fit = np.linalg.lstsq(design, p, rcond=None)[0]
        center, velocity, _ = fit
        rms = np.sqrt(np.mean(np.sum((p - design @ fit) ** 2, axis=1)))
        if (
            rms <= 0.10
            and 6 < abs(velocity[0]) < 55
            and center[2] > 0.08
            and abs(center[1] - 5.485) < 6
        ):
            result[int(i)] = center
    return result


def pixels(row, points):
    cam = row["camera"]
    w, h = cam["image_size_px"]
    out = {}
    for i, p in points.items():
        xy = project(cam, p)
        if xy is not None and 0 <= xy[0] < w and 0 <= xy[1] < h:
            out[i] = xy
    return out


def distances(row, cache, proxy):
    path = path_for(row)
    records = []
    for i, p in proxy.items():

        def distance(xy, p=p):
            return math.dist(p, xy[:2]) if xy is not None else np.inf

        raw = min(map(distance, cache["blobs"][i]), default=np.inf)
        online = distance(cache["selected"].get(str(i)))
        chosen = distance(path.get(i))
        weak = min(map(distance, cache["weak"][i]), default=np.inf) if "weak" in cache else np.inf
        records.append([raw, online, chosen, weak])
    return np.asarray(records).reshape(-1, 4)


def counts(errors, radius):
    raw, online, path, weak = (errors <= radius).T
    return {
        "supported": len(raw),
        "no_candidate": int(sum(~raw)),
        "rejected": int(sum(raw & ~path)),
        "tracked": int(sum(path)),
        "greedy": int(sum(online)),
        "weak_only": int(sum(weak & ~raw)),
    }


def correction(row, cache, proxy, arm, radius=12):
    """Diagnostic interventions only, with no event labels or tagger outputs."""
    path = path_for(row)
    for i, p in proxy.items():
        if i in path and math.dist(path[i], p) <= radius:
            continue
        choices = cache["blobs"][i]
        best = min(choices, key=lambda q, p=p: math.dist(q[:2], p), default=None)
        if best and math.dist(best[:2], p) <= radius:
            path[i] = best[:2]
        elif arm == "projected":
            path[i] = p
    return replace(row, path)


def pair_views(key):
    row, cache = primary(key)
    views = [(row, cache)]
    for j, _ in PAIRS[key][2]:
        dest = OUT / f"{key}-{j}"
        if key == "train2" and j == 28:
            dest = Path("stereo")
        if (dest / "input.jsonl").exists():
            other = next(read_rows(dest / "input.jsonl"))
            views.append(view(dict(other, id=f"{key}-{j}"), dest / "candidates.json"))
    return views


def consensus(paths):
    # Prefer agreement where multiple independent reconstructions overlap.
    out = {}
    for i in set().union(*(set(path) for path in paths)):
        values = [path[i] for path in paths if i in path]
        center = np.median(values, axis=0)
        if max(math.dist(p, center) for p in values) <= 10:
            out[i] = center.tolist()
    return out


def checked_external(proxy, local, times):
    """Check each 30s block on shared predictions outside the target's half-second neighborhood.

    Independent refers to triangulation only. Clock estimation and quality checks still
    use the primary camera. Never count absence of a usable estimate as a detector miss.
    """
    times = np.asarray(times)
    common = sorted(set(proxy) & set(local))
    offsets = np.asarray([math.dist(proxy[i], local[i]) for i in common])
    t = times[common]
    kept = {}
    for i, p in proxy.items():
        mask = (t // 30 == times[i] // 30) & (abs(t - times[i]) > 0.5)
        if (
            mask.sum() >= 12
            and np.median(offsets[mask]) <= 8
            and np.quantile(offsets[mask], 0.90) <= 16
        ):
            kept[i] = p
    return kept


def audit(key):
    views = pair_views(key)
    matrix = {}
    projections = [[] for _ in views]
    signals = [rays(r) for r, _ in views]
    for a, b in itertools.combinations(range(len(views)), 2):
        d = sync(signals[a], signals[b])
        matrix[a, b] = d
        print(views[a][0]["id"], views[b][0]["id"], d, flush=True)
        if not d["accepted"]:
            continue
        for j, k in [(a, b), (b, a)]:
            row, _ = views[j]
            times = np.asarray(row["frame_times_s"])
            pts = intersect(signals[j], signals[k], d["lag"] if j == a else -d["lag"])
            # "active" is defined on the first camera's clock.
            first = times if j == a else times - d["lag"]
            supported = positions(pts, times, True)
            projections[j].append(
                pixels(
                    row, {i: p for i, p in supported.items() if int(first[i] // 30) in d["active"]}
                )
            )
    # Two other cameras estimate the trajectory without target-camera detections.
    # Require a consistent loop of three independently synchronized pairs.
    independent = []
    for a, b in itertools.combinations(range(1, len(views)), 2):
        u, v, w = matrix[0, a], matrix[0, b], matrix[a, b]
        if not all(d["accepted"] for d in (u, v, w)) or abs(u["lag"] + w["lag"] - v["lag"]) > 0.020:
            continue
        t = np.asarray(views[0][0]["frame_times_s"]) + u["lag"]
        pts = intersect(signals[a], signals[b], w["lag"])
        supported = positions(pts, t, False)
        common = set(u["active"]) & set(v["active"])
        independent.append(
            pixels(
                views[0][0],
                {
                    i: p
                    for i, p in supported.items()
                    if int((t[i] - u["lag"]) // 30) in common and int(t[i] // 30) in w["active"]
                },
            )
        )
    raw_external = consensus(independent)
    local = consensus(projections[0])
    separate = consensus(
        [checked_external(p, local, views[0][0]["frame_times_s"]) for p in independent]
    )
    report = {"pairs": {f"{a}-{b}": v for (a, b), v in matrix.items()}, "views": {}}
    report["external_unchecked"] = len(raw_external)
    report["frames"] = sum(len(r["frame_times_s"]) for r, _ in views)
    report["views_in_order"] = [r["id"] for r, _ in views]
    targets = {}
    for j, (row, data) in enumerate(views):
        p = consensus(projections[j])
        err = distances(row, data, p)
        report["views"][row["id"]] = {r: counts(err, r) for r in (8, 12, 20)}
        if j == 0:
            targets = p
            report["separate"] = {r: counts(distances(row, data, separate), r) for r in (8, 12, 20)}
    print(
        key,
        "target",
        report["views"][key][12],
        "other cameras only",
        report["separate"][12],
        flush=True,
    )
    return report, targets, separate


def run(keys, dest):
    dest.mkdir()
    for key in keys:
        report, targets, separate = audit(key)
        (dest / f"{key}.json").write_text(json.dumps(report, allow_nan=False, indent=2))
        (dest / f"{key}-proxy.json").write_text(json.dumps([targets, separate], allow_nan=False))


def interventions(dest):
    rows = []
    for key in PAIRS:
        row, data = primary(key)
        both, other = load(dest / f"{key}-proxy.json")
        from motion_support import recover

        for use_extension, name in ((False, "bridge"), (True, "extend")):
            path = recover(row["frame_times_s"], path_for(row), data["weak"], use_extension)
            rows.append(dict(replace(row, path), id=f"{key}-{name}"))
        for arm in ["original", "candidate", "projected", "external"]:
            proxy = {int(i): p for i, p in (other if arm == "external" else both).items()}
            changed = (
                row
                if arm == "original"
                else correction(row, data, proxy, "projected" if arm == "external" else arm)
            )
            rows.append(dict(changed, id=f"{key}-{arm}"))
    write(dest / "intervention.jsonl", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--keys", nargs="+", choices=list(PAIRS), default=list(PAIRS))
    p.add_argument("--intervene", action="store_true")
    args = p.parse_args()
    if args.intervene and set(args.keys) != set(PAIRS):
        p.error("Interventions require all reviewed clips")
    run(args.keys, args.dest)
    if args.intervene:
        interventions(args.dest)
