"""Build independent SciPy references and audit jerk penalties on AD validation flights."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline


FPS = np.float32(60_000 / 1001)
KNOTS = [0, 0, 0, 0, 1 / 3, 2 / 3, 1, 1, 1, 1]
PENALTIES = (0., 1e-8, 1e-7, 1e-6, 1e-5)


def fit(times, targets, weights, samples, jerk):
    bounds = times[[0, -1]].astype(np.float64)
    span = bounds[1] - bounds[0]
    spline = BSpline(KNOTS, np.eye(6), 3)
    basis = spline((times - bounds[0]) / span)
    query = spline((samples - bounds[0]) / span)
    acceleration_change = spline.derivative(3)((np.arange(3) + 0.5) / 3)
    jerk_strength = jerk / span**5
    ridge = np.clip(0.01 * jerk_strength, 1e-10, 1e-6)
    penalty = jerk_strength * (acceleration_change.T @ acceleration_change) / 3
    penalty += np.eye(6) * ridge
    weights = weights / weights.sum()
    center = weights @ targets
    targets = targets - center
    robust = np.ones(len(times))
    for _ in range(3):
        effective = weights * robust
        controls = np.linalg.solve(basis.T @ (effective[:, None] * basis) + penalty,
                                   basis.T @ (effective[:, None] * targets))
        distance = np.linalg.norm(basis @ controls - targets, axis=1)
        robust = 1 / np.hypot(1, distance / 0.6)
    return query @ controls + center


def scenarios(times, positions):
    keep = np.ones(len(times), dtype=bool)
    middle = len(times) // 2
    keep[middle - 3:middle + 3] = False
    corrupted = positions.copy()
    block = slice(middle - 2, middle + 2)
    fraction = np.linspace(0, 1, 4)[:, None]
    corrupted[block] = positions[middle - 2] + [2.5, -2.5, .7] + fraction * [.05, -.04, .02]
    rejected = np.ones(len(times))
    rejected[block] = 0
    return {
        "clean": (times, positions, np.ones(len(times))),
        "gap": (times[keep], positions[keep], np.ones(keep.sum())),
        "wrong_uniform": (times, corrupted, np.ones(len(times))),
        "wrong_oracle": (times, corrupted, rejected),
    }


def evaluate(data):
    fixtures, scores = [], {}
    for line in data.open():
        record = json.loads(line)
        if record["split"] != "validation" or not record["flight_supervision"]:
            continue
        truth = record["trajectory"]
        duration = truth["times_s"][-1]
        times = np.arange(int(duration * FPS) + 1, dtype=np.float32) / FPS
        if len(times) < 12:
            continue
        positions = np.column_stack([
            np.interp(times, truth["times_s"], axis) for axis in np.array(truth["positions_m"]).T
        ])
        for label, (observed, targets, weights) in scenarios(times, positions).items():
            for jerk in PENALTIES:
                prediction = fit(observed, targets, weights, times, jerk)
                error = np.sqrt(np.mean(np.sum((prediction - positions)**2, axis=1)))
                for group in ("all", record["stroke"]):
                    scores.setdefault((jerk, label, group), []).append(error)
                if jerk == 1e-7 and record["stroke"] in ("groundstroke", "lob", "serve") and not any(
                    case["label"] == f"{record['stroke']}/{label}" for case in fixtures
                ):
                    fixtures.append(dict(label=f"{record['stroke']}/{label}", jerk=jerk,
                                         detection_times_s=observed.tolist(), targets_m=targets.tolist(),
                                         confidence=weights.tolist(), score_times_s=times.tolist(),
                                         fitted_positions_m=prediction.tolist()))
    if not fixtures:
        raise ValueError("AD validation data supplied no suitable fixture flights")
    summaries = [
        dict(jerk=jerk, scenario=label, group=group, flights=len(errors),
             path_rmse_p50_m=float(np.quantile(errors, .5)),
             path_rmse_p95_m=float(np.quantile(errors, .95)))
        for (jerk, label, group), errors in sorted(scores.items())
    ]
    return fixtures, summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    fixtures, summary = evaluate(args.data)
    args.fixture.write_text(json.dumps(fixtures, allow_nan=False))
    args.summary.write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
