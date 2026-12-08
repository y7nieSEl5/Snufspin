"""Export inspected AD labels and independent decoder fixtures on sc4."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from benchmarks.trajectory.ad_representations import drag_motion, read_flight, spline_basis, write_json
from benchmarks.trajectory.sample_ad import REVISION, tar_arrays


COURT_OFFSET = np.array([11.885, 5.485, 0])
DRAG = 0.044888822726546075


def read_spins(sample, ids):
    spins = {}
    for path in sorted((sample.parent / "ranges").glob("*.bin")):
        for shot, _, values in tar_arrays(path.read_bytes(), {"rotations"}):
            if shot in ids:
                spins[shot] = values
    return spins


def as_list(values):
    return np.round(values, 7).tolist()


def export(manifests, destination, base_export=None):
    base = base_export.read_bytes().splitlines() if base_export else []
    base_ids = set()
    counts, strokes = Counter(), Counter()
    for line in base:
        shot = json.loads(line)
        if shot["id"] in base_ids:
            raise ValueError(f"base export contains duplicate shot ID {shot['id']}")
        base_ids.add(shot["id"])
        counts[shot["split"]] += 1
        strokes[shot["stroke"]] += 1
    shots, signs = {}, []
    for manifest in manifests:
        revision, *ids = manifest.read_text().splitlines()
        if revision != REVISION:
            raise ValueError(f"unexpected archive revision in {manifest}")
        spins = read_spins(manifest, set(ids) - base_ids - shots.keys())
        for shot in ids:
            if shot in base_ids or shot in shots:
                continue
            stroke = shot.split("/", 1)[0]
            path = manifest.parent / "flights" / (shot.replace("/", "__") + ".npz")
            with np.load(path, allow_pickle=False) as raw:
                original_times = raw["times"]
                first = np.searchsorted(original_times, 0., side="right")
                if stroke == "toss":
                    times = original_times[first:] - original_times[first]
                    positions = raw["positions"][first:]
                    velocities = raw["velocities"][first:]
                else:
                    flight, _ = read_flight(shot, path)
                    if flight is None:
                        continue
                    times, positions, velocities = flight.times, flight.positions, flight.velocities
            if len(times) < 10 or not 0.12 <= times[-1] <= 8.0:
                continue
            rotations = spins.get(shot)
            spin = None
            if rotations is not None and rotations.shape == (len(original_times), 3) and stroke != "toss":
                index = int(np.searchsorted(times, 0.018))
                v = velocities[0] / np.linalg.norm(velocities[0])
                left = np.cross([0., 0., 1.], v)
                left /= np.linalg.norm(left)
                up = np.cross(v, left)
                # Across the two travel directions the cached launch vectors
                # behave as court-space axes with the opposite Magnus sign.
                spin = -np.array([rotations[first] @ left, rotations[first] @ up])
                a = (velocities[index + 4] - velocities[index - 4]) / (times[index + 4] - times[index - 4])
                lift = a - [0., 0., -9.80665]
                if np.isfinite(spin).all():
                    signs.append([*spin, lift @ up, lift @ left])
            # Tosses supply classification. Their release and termination
            # semantics differ from hit-to-bounce flight supervision.
            shots[shot] = {
                "id": shot,
                "stroke": stroke,
                "spin_rad_s": as_list(spin) if spin is not None and np.isfinite(spin).all() and stroke != "toss" else None,
                "flight_supervision": stroke != "toss",
                "trajectory": {
                    "times_s": as_list(times),
                    "positions_m": as_list(positions + COURT_OFFSET),
                    "velocity_m_s": as_list(velocities),
                },
            }
    by_stroke = defaultdict(list)
    for shot in shots.values():
        by_stroke[shot["stroke"]].append(shot)
    if not signs:
        raise ValueError("no new flights with spin labels for the AD acceleration check")
    labeled = np.asarray(signs)
    top_corr = float(np.corrcoef(labeled[:, 0], labeled[:, 2])[0, 1])
    side_corr = float(np.corrcoef(labeled[:, 1], labeled[:, 3])[0, 1])
    if not top_corr < -0.3 or not side_corr > 0.3:
        raise ValueError(f"launch spin signs not supported by the AD acceleration check: {top_corr}, {side_corr}")
    with destination.open("w", encoding="utf-8") as stream:
        for line in base:
            stream.write(line.decode("utf-8") + "\n")
        for _, group in sorted(by_stroke.items()):
            group.sort(key=lambda shot: sha256(("shot-model-v1/" + shot["id"]).encode()).digest())
            holdout = max(1, round(0.15 * len(group)))
            for i, shot in enumerate(group):
                split = "test" if i < holdout else "validation" if i < 2 * holdout else "train"
                shot["split"] = split
                counts[split] += 1
                strokes[shot["stroke"]] += 1
                stream.write(json.dumps(shot, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps({"shots_by_split": counts, "shots_by_stroke": strokes, "added_shots": len(shots),
                      "spin_sign_samples": len(signs), "top_vs_up_correlation": top_corr,
                      "side_vs_left_correlation": side_corr}, indent=2))


def fixture(output):
    times = np.linspace(0., 1., 49)
    drag, spline, durations = [], [], [0.63, 1.84, 3.58]
    for i, duration in enumerate(durations):
        launch = np.array([3 + i, 2.5, 1.7, 36 - 9 * i, 4 - 3 * i, 3 + 4 * i])
        control = np.array([[2, 3, 2], [5, 2, 2.5], [9, 3.2, 4 + i], [15, 2, 4], [19, 2.6, 2], [21, 3, .033]])
        p, v = drag_motion(launch, times * duration, DRAG)
        drag.append({"parameters": launch.tolist(), "positions_m": p.tolist(), "velocity_m_s": v.tolist()})
        p = spline_basis(times * duration, duration, 6) @ control
        v = spline_basis(times * duration, duration, 6, derivative=1) @ control
        spline.append({"parameters": control.ravel().tolist(), "positions_m": p.tolist(), "velocity_m_s": v.tolist()})
    write_json(output, {"duration_s": durations, "drag": drag, "spline": spline})


if __name__ == "__main__":
    if sys.argv[1:2] == ["two-arc"]:
        from benchmarks.trajectory.two_arc.ad_examples import main

        main(sys.argv[2:])
        sys.exit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("samples", type=Path, nargs="+")
    parser.add_argument("--base-export", type=Path,
                        help="Preserve shots and splits from an existing export and add new IDs")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export(args.samples, args.output, args.base_export)
    fixture(args.fixture)
