"""Compare 3D airborne representations on a frozen AD-Trajectories sample."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import BSpline
from scipy.optimize import least_squares

from snufspin.flight import _GRAVITY, _trajectory


BALL_RADIUS_M = 0.033
MIN_DURATION_S = 0.12
SPLINE_NAMES = tuple(f"spline_{count}" for count in range(4, 9))
MODELS = ("gravity", "drag", *SPLINE_NAMES)
TARGETS = {
    "path_rmse_m": 0.05,
    "average_speed_absolute_error_kmh": 1.0,
    "velocity_rmse_m_s": 1.0,
}


@dataclass(frozen=True)
class Flight:
    shot: str
    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    duration: float


def read_flight(shot, path):
    with np.load(path, allow_pickle=False) as record:
        times = record["times"]
        positions = record["positions"]
        velocities = record["velocities"]
        bounces = np.atleast_1d(record["bounces"])
    if not (positions.shape == velocities.shape == (len(times), 3)
            and np.isfinite(times).all() and np.isfinite(positions).all()
            and np.isfinite(velocities).all() and np.all(np.diff(times) > 0)):
        raise ValueError(f"invalid AD trajectory {shot}")

    positive_bounces = bounces[np.isfinite(bounces) & (bounces > 0)]
    if not len(positive_bounces) or positive_bounces.min() > times[-1] + 0.004:
        return None, "no_recorded_in_clip_bounce"
    annotated_bounce = float(positive_bounces.min())
    heights = positions[:, 2]
    crossings = np.flatnonzero(
        (heights[:-1] > BALL_RADIUS_M) & (heights[1:] <= BALL_RADIUS_M)
        & (times[1:] > annotated_bounce - 0.05) & (times[1:] <= annotated_bounce + 0.004)
    )
    if not len(crossings):
        return None, "no_first_contact_height_crossing"
    last = int(crossings[0])
    contact = np.interp(BALL_RADIUS_M, heights[last:last + 2][::-1], times[last:last + 2][::-1])
    first = int(np.searchsorted(times, 0.0, side="right"))
    duration = float(contact - times[first])
    if duration < MIN_DURATION_S:
        return None, "airborne_interval_too_short"
    frames = slice(first, last + 1)
    return Flight(shot, times[frames] - times[first], positions[frames], velocities[frames], duration), None


def load_sample(manifest):
    revision, *names = manifest.read_text(encoding="utf-8").splitlines()
    groups = defaultdict(list)
    exclusions = Counter()
    for shot in names:
        path = manifest.parent / "flights" / (shot.replace("/", "__") + ".npz")
        flight, reason = read_flight(shot, path)
        if flight is None:
            exclusions[reason] += 1
        else:
            groups[shot.rsplit("/", 1)[0]].append(flight)
    development, test = [], []
    for group in sorted(groups):
        flights = sorted(groups[group], key=lambda flight: sha256(flight.shot.encode()).digest())
        n_dev = max(1, len(flights) // 4) if len(flights) >= 2 else 0
        development.extend(flights[:n_dev])
        test.extend(flights[n_dev:])
    return development, test, {
        "revision": revision,
        "sample_manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
        "sampled": len(names),
        "exclusions": dict(exclusions),
        "development": len(development),
        "test": len(test),
        "test_strokes": dict(Counter(flight.shot.split("/", 1)[0] for flight in test)),
    }


def drag_from_positions(flights):
    """Estimate a single quadratic-drag coefficient on development flights only."""
    coefficients = []
    for flight in flights:
        # Ignore both ends when taking finite differences around the simulator events.
        times, p = flight.times[4:-4], flight.positions[4:-4]
        if len(times) < 3:
            continue
        velocity = np.gradient(p, times, axis=0, edge_order=2)[1:-1]
        acceleration = 2 * (np.diff(p, axis=0)[1:] / np.diff(times)[1:, None]
                            - np.diff(p, axis=0)[:-1] / np.diff(times)[:-1, None])
        acceleration /= (times[2:] - times[:-2])[:, None]
        q = -np.linalg.norm(velocity, axis=1)[:, None] * velocity
        # Lift perpendicular to velocity has zero contribution to this projection.
        coefficients.append(float(np.sum((acceleration - _GRAVITY) * q) / np.sum(q * q)))
    beta = float(np.median(coefficients))
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("the development flights did not yield positive quadratic drag")
    return beta


def drag_motion(launch, times, beta):
    def derivative(_, state):
        velocity = state[3:]
        return np.r_[velocity, _GRAVITY - beta * np.linalg.norm(velocity) * velocity]

    result = solve_ivp(derivative, (0.0, float(times[-1])), launch, method="DOP853",
                       rtol=2e-8, atol=1e-9, dense_output=True)
    if not result.success:
        raise RuntimeError(result.message)
    samples = result.sol(times).T
    return samples[:, :3], samples[:, 3:]


def spline_basis(times, duration, count, derivative=0):
    interior = np.arange(1, count - 3) / (count - 3)
    knots = np.r_[np.zeros(4), interior, np.ones(4)]
    basis = BSpline(knots, np.eye(count), 3)
    return basis(times / duration, nu=derivative) / duration ** derivative


def evaluate(model, parameters, times, duration, beta):
    if model == "gravity":
        return _trajectory(parameters, times, 0.0, 1.0), parameters[3:] + times[:, None] * _GRAVITY
    if model == "drag":
        return drag_motion(parameters, times, beta)
    count = len(parameters) // 3
    controls = parameters.reshape(count, 3)
    return (spline_basis(times, duration, count) @ controls,
            spline_basis(times, duration, count, derivative=1) @ controls)


def metrics(flight, positions, velocities):
    def vector_rmse(errors):
        return float(np.sqrt(np.mean(np.sum(errors * errors, axis=1))))

    def speed(samples):
        return 3.6 * np.linalg.norm(np.diff(samples, axis=0), axis=1).sum() / (flight.times[-1] - flight.times[0])

    truth_speed, fitted_speed = map(speed, (flight.positions, positions))
    return {
        "path_rmse_m": vector_rmse(positions - flight.positions),
        "average_speed_absolute_error_kmh": float(abs(fitted_speed - truth_speed)),
        "velocity_rmse_m_s": vector_rmse(velocities - flight.velocities),
        "ad_average_speed_kmh": float(truth_speed),
        "fitted_average_speed_kmh": float(fitted_speed),
    }


def oracle_flight(flight, beta):
    times, positions = flight.times, flight.positions
    target = positions - 0.5 * times[:, None] ** 2 * _GRAVITY
    gravity = np.linalg.lstsq(np.column_stack((np.ones(len(times)), times)), target, rcond=None)[0].ravel()
    drag = least_squares(lambda state: (drag_motion(state, times, beta)[0] - positions).ravel(),
                         gravity, x_scale="jac", max_nfev=80)
    if not drag.success:
        raise RuntimeError(f"oracle drag fit failed for {flight.shot}: {drag.message}")
    parameters = {"gravity": gravity, "drag": drag.x}
    for count in range(4, 9):
        basis = spline_basis(times, flight.duration, count)
        parameters[f"spline_{count}"] = np.linalg.lstsq(basis, positions, rcond=None)[0].ravel()
    return {
        "shot": flight.shot,
        "duration_s": flight.duration,
        "samples": len(times),
        "models": {model: metrics(flight, *evaluate(model, state, times, flight.duration, beta))
                   for model, state in parameters.items()},
    }


def summarize(rows):
    return {
        key: dict(zip(("p50", "p90", "max"), map(float, np.percentile([row[key] for row in rows], [50, 90, 100]))))
        for key in TARGETS
    } if rows else None


def run_oracle(manifest, workers):
    development, test, dataset = load_sample(manifest)
    beta = drag_from_positions(development)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        score = partial(oracle_flight, beta=beta)
        dev_rows = list(pool.map(score, development, chunksize=4))
        test_rows = list(pool.map(score, test, chunksize=4))
    dev = {model: summarize([row["models"][model] for row in dev_rows]) for model in MODELS}
    test_summary = {model: summarize([row["models"][model] for row in test_rows]) for model in MODELS}
    stroke_summaries = {
        stroke: {model: summarize([r["models"][model] for r in test_rows if r["shot"].startswith(stroke + "/")])
                 for model in MODELS}
        for stroke in dataset["test_strokes"]
    }
    passing = [model for model in MODELS if all(dev[model][metric]["p90"] <= target for metric, target in TARGETS.items())]
    selected_spline = next((model for model in passing if model in SPLINE_NAMES), None)
    return {
        "dataset": dataset,
        "fixed_quadratic_drag_per_m": beta,
        "selection_targets_development_p90": TARGETS,
        "passing": passing,
        "simplest_passing_spline": selected_spline,
        "summary": {"development": dev, "test": test_summary, "test_by_stroke": stroke_summaries},
        "per_shot": {"development": dev_rows, "test": test_rows},
    }


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    write_json(args.output, run_oracle(args.sample, args.workers))
