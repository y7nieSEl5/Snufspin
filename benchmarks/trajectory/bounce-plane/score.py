"""Paired frozen-checkpoint experiment on the oblique held-out camera benchmark."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from refinement import Curve, adjust, direction, estimate, RADIUS

DT = 1001 / 60000
ROOT = Path(__file__).resolve().parents[2]
METRICS = ["path_m", "speed_kmh", "landing_m", "plane_residual_m"]
ARMS = [("baseline", "exact", None, False), ("baseline_round", "round", None, False),
        ("baseline_jitter", "jitter", None, False)]
for mode in ("offset", "scale"):
    for clock, soft in [("exact", False), ("round", True), ("jitter", False), ("jitter", True)]:
        ARMS.append((f"{mode}_{clock}_{'soft' if soft else 'hard'}", clock, mode, soft))


def load_rows(split):
    with open(f"{split}.jsonl") as file:
        for line in file:
            yield json.loads(line)


def area_visible(camera, pos):
    if pos is None:
        return False
    xyz = np.array(camera["world_to_camera"]) @ (pos - np.array(camera["position_m"]))
    if xyz[2] <= 0.01:
        return False
    pixel = xyz[:2] / xyz[2] * camera["focal_px"] + camera["principal_px"]
    return np.all(pixel >= 0) and np.all(pixel < camera["image_size_px"])


def frame_times(key, tb):
    # Use one seeded frame label per physical shot across its three camera views.
    idx = int.from_bytes(hashlib.sha256(("bounce-plane-v1/" + key).encode()).digest()[:4], "big") % 4
    center = int(np.floor(tb / DT + 0.5))
    return {"exact": (tb, 0.), "round": (center * DT, DT / np.sqrt(12)),
            "jitter": ((center + (-1, 0, 0, 1)[idx]) * DT, DT * np.sqrt(1/12 + 1/2))}


def incoming(row, curve):
    times = np.asarray(row["times"])
    mask = (curve.start <= times) & (times <= curve.end)
    times = times[mask]
    assert len(times) >= 2
    return times, curve.at(times)[0], np.asarray(row["reference"])[mask]


def visible_event(row, curve, contact):
    # Simulate an independent contact annotation when the renderer sees the ball
    # on both camera frames straddling impact. Never hand these pixels to the fit.
    if not all(area_visible(row["render_camera"], contact[k]) for k in ("floor_xyz", "ceil_xyz")):
        return False
    floor_t = np.floor(contact["time"] / DT) * DT
    return abs(curve.end - floor_t) <= DT + 1e-6


def calibrate(contacts):
    per_mode = defaultdict(list)
    for row in load_rows("validation"):
        if not row["supported"]:
            continue
        curve = Curve(row["supported"])
        if not visible_event(row, curve, contacts[row["id"]]):
            continue
        _, positions, reference = incoming(row, curve)
        origin = np.array(row["camera"]["position_m"])
        for mode in ("offset", "scale"):
            d = direction(positions, origin, mode)
            correction = np.sum(d * (reference - positions)) / np.sum(d*d)
            per_mode[mode].append(float(correction))
    # Zero-centered Gaussian prior, robust scale fitted on validation only.
    return {k: float(np.median(np.abs(v)) / 0.67448975) for k, v in per_mode.items()}, len(per_mode["offset"])


def distance(path):
    return np.linalg.norm(np.diff(path, axis=0), axis=1).sum()


def metrics(path, reference, elapsed, event, xy):
    result = {"path_m": float(np.sqrt(np.mean(np.sum((path-reference)**2, axis=1)))),
              "speed_kmh": float(abs(distance(path) - distance(reference)) * 3.6 / elapsed)}
    if event is not None:
        result.update(landing_m=float(np.linalg.norm(event[:2] - xy)),
                      plane_residual_m=float(abs(event[2] - RADIUS)))
    return result


def evaluate(contacts, priors):
    rows = []
    for row in load_rows("test"):
        key = row["id"]
        contact = contacts[key]
        clocks = frame_times(key, contact["time"])
        for track in ("raw", "supported"):
            if row[track] is None:
                continue
            curve = Curve(row[track])
            times, positions, reference = incoming(row, curve)
            eligible = bool(row["supported"]) and visible_event(row, curve, contact)
            origin = np.array(row["camera"]["position_m"])
            ranges = np.linalg.norm(positions - origin, axis=1)
            common = dict(id=key, region=row["region"], track=track, eligible=eligible,
                          frames=len(times), last_detection_gap_s=contact["time"]-row["last_detection"],
                          jitter_error_s=clocks["jitter"][0]-contact["time"])
            for name, clock, mode, soft in ARMS:
                path = positions
                event = None
                fallback = False
                if eligible:
                    te, st = clocks[clock]
                    event, _ = curve.at(te)
                    if mode:
                        amount = estimate(curve, origin, te, mode, priors[mode], st, soft)
                        # Inadmissible (behind-camera) solutions fall back to the baseline.
                        if mode == "scale":
                            valid = amount is not None and 1 + amount > 0
                        else:
                            valid = amount is not None and min(ranges.min(), np.linalg.norm(event-origin)) + amount > 0
                        if valid:
                            path = adjust(positions, origin, mode, amount)
                            event = adjust(event, origin, mode, amount)
                            if not soft:
                                assert abs(event[2] - RADIUS) < 1e-8
                        else:
                            fallback = True
                stats = metrics(path, reference, times[-1]-times[0], event, contact["xy"])
                assert all(np.isfinite(list(stats.values())))
                rows.append(dict(**common, arm=name, fallback=fallback, **stats))
    return rows


def summarize(rows):
    summary = {}
    for track in ("raw", "supported"):
        for scope in ("all", "eligible"):
            sel = [r for r in rows if r["track"] == track and (scope == "all" or r["eligible"])]
            section = {}
            for name, _, _, _ in ARMS:
                arm = [r for r in sel if r["arm"] == name]
                measures = {}
                for metric in METRICS:
                    values = [r[metric] for r in arm if metric in r]
                    if values:
                        p50, p90 = np.percentile(values, [50, 90])
                        measures[metric] = dict(n=len(values), p50=p50, p90=p90)
                section[name] = dict(views=len(arm), shots=len({r["id"] for r in arm}),
                                     fallback=sum(r["fallback"] for r in arm), **measures)
            summary[f"{track}_{scope}"] = section
    return summary


def paired_intervals(rows):
    # Resample shots with all their eligible regions together.
    sel = [r for r in rows if r["track"] == "supported" and r["eligible"]]
    arms = defaultdict(list)
    for r in sel:
        arms[r["arm"]].append(r)
    keys = [(r["id"], r["region"]) for r in arms["baseline"]]
    assert all([(r["id"], r["region"]) for r in arm] == keys for arm in arms.values())
    by_shot = defaultdict(list)
    for i, (key, _) in enumerate(keys):
        by_shot[key].append(i)
    groups = list(by_shot.values())
    rng = np.random.default_rng(731)
    samples = [np.concatenate([groups[i] for i in draw])
               for draw in rng.integers(len(groups), size=(1000, len(groups)))]
    result = {}
    for name, clock, mode, _ in ARMS:
        if mode is None:
            continue
        baseline = "baseline" if clock == "exact" else f"baseline_{clock}"
        result[name] = {}
        for metric in METRICS[:3]:
            before = np.array([r[metric] for r in arms[baseline]])
            after = np.array([r[metric] for r in arms[name]])
            deltas = [np.median(after[i])-np.median(before[i]) for i in samples]
            result[name][metric] = dict(delta=float(np.median(after)-np.median(before)),
                                        ci95=np.percentile(deltas, [2.5, 97.5]).tolist(),
                                        fraction_improved=float(np.mean(after < before)))
    return result


if __name__ == "__main__":
    contacts = json.loads(Path("contacts.json").read_text())
    priors, n_calibration = calibrate(contacts)
    rows = evaluate(contacts, priors)
    summary = summarize(rows)
    tests = json.loads((ROOT / "runs/c-physical-test-oblique.json").read_text())
    for track, original in [("raw", "observed_interval_diagnostic"), ("supported", "supported")]:
        archived = tests["aggregate"][original]
        reproduced = summary[f"{track}_all"]["baseline"]
        for metric, old in [("path_m", "path_rmse_m"), ("speed_kmh", "average_speed_absolute_error_kmh")]:
            assert reproduced[metric]["n"] == archived[old]["count"]
            for q in ("p50", "p90"):
                assert abs(reproduced[metric][q] - archived[old][q]) < 0.001, (track, metric, q, reproduced[metric], archived[old])
    with open("per-view.csv", "w") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0].keys()) +
                                [k for k in METRICS if k not in rows[0]])
        writer.writeheader()
        writer.writerows(rows)
    Path("results.json").write_text(json.dumps(dict(prior_sd=priors, calibration_views=n_calibration,
            groups=summary, paired=paired_intervals(rows)), indent=2, allow_nan=False))
