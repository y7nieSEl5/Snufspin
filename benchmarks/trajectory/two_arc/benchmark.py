"""Run the paired two-arc experiment and score against withheld AD references."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .ad_examples import BOUNCE_PLANE, DT, WINDOWS, at, jsonl, write_line
from .fit import IncomingProblem, fit_tracks, select
from magnus import inputs as legacy_inputs, solve as legacy_fit
from refinement import Curve
from score import incoming as legacy_frames, metrics


ARMS = ("frozen", "independent", "locked", "shared", "hard_incoming")


def key(row):
    return row["id"], row["region"]


def rmse(a, b):
    return float(np.sqrt(np.mean(np.sum((a-b)**2, axis=1))))


def radial(p, v, origin):
    ray = p - origin
    return (ray*v).sum(axis=1) / np.linalg.norm(ray, axis=1)


def speed(v):
    return np.linalg.norm(v) * 3.6


def score(fit, row, reference, t, xyz, outgoing_t):
    p, v = fit.incoming.at(t)
    p_contact, v_contact = fit.incoming.at(fit.time)
    center = np.asarray(row["camera"]["position_m"])
    source = reference["incoming"]
    v_ref = at(source["times_s"], np.asarray(source["velocity_m_s"]), t)
    error_rate = radial(p, v, center) - radial(xyz, v_ref, center)
    truth_xy = np.asarray(reference["xy_m"])
    result = metrics(p, xyz, t[-1]-t[0], p_contact, truth_xy)
    result.update(status=fit.status, depth_rate_m_s=float(np.sqrt(np.mean(error_rate**2))),
                  incoming_impact_time_error_ms=float(1000 * (fit.time-reference["time_s"])))
    before = reference["before"]["velocity_m_s"]
    if before is not None:
        result.update(incoming_contact_speed_kmh=float(abs(speed(v_contact)-speed(before))),
                      incoming_contact_velocity_m_s=float(np.linalg.norm(v_contact-before)))
    if fit.rebound is not None:
        rebound = fit.rebound
        result.update(outgoing_landing_m=float(np.linalg.norm(rebound.xy-truth_xy)),
                      arc_landing_disagreement_m=float(np.linalg.norm(rebound.xy-p_contact[:2])))
        if len(outgoing_t):
            track = reference["outgoing"]
            out_xyz = at(track["times_s"], np.asarray(track["positions_m"]), outgoing_t)
            path = rebound.at(outgoing_t)
            result["outgoing_path_m"] = rmse(path, out_xyz)
            if len(outgoing_t) >= 2:
                result["outgoing_speed_kmh"] = metrics(path, out_xyz, outgoing_t[-1]-outgoing_t[0],
                                                       None, None)["speed_kmh"]
        after = reference["after"]["velocity_m_s"]
        if after is not None:
            result.update(outgoing_contact_speed_kmh=float(abs(speed(rebound.velocity)-speed(after))),
                          outgoing_contact_velocity_m_s=float(np.linalg.norm(rebound.velocity-after)),
                          outgoing_speed_estimate_kmh=float(speed(rebound.velocity)))
    return result


def evaluate(item, config, clocks):
    row, view, truth = item
    if not row["eligible"]:
        return [], None
    raw_curve = Curve(row["supported"])
    t, _, xyz = legacy_frames({"times": view["incoming_times_s"], "reference": view["incoming_positions_m"]},
                              raw_curve)
    rows, parity = [], None
    for clock in clocks:
        mark = row["marks"][clock]
        problem = IncomingProblem(row, mark, config)
        hard = problem.hard_contact()
        if clock == "jitter":
            cal, weight, prior = config
            d = legacy_inputs(row, raw_curve, {"time": truth["time_s"]})
            c, ok = legacy_fit(d, row["spin_predicted"], cal, weight, prior)
            # The replay deliberately masks all outgoing points. It must match
            # the original incoming implementation on every eligible view.
            masked, _ = fit_tracks(row, problem, hard, [])
            for fit in masked.values():
                np.testing.assert_array_equal(fit.incoming.controls, c)
            assert ok == problem.converged
            parity = metrics(problem.frozen.at(t)[0], xyz, t[-1]-t[0], None, None)
        frozen_score = score(problem.frozen_fit, row, truth, t, xyz, [])
        hard_score = score(hard, row, truth, t, xyz, [])
        width = row["camera"]["image_size_px"][0]
        for window, duration in WINDOWS.items():
            outgoing_t = np.array([d["time_s"] for d in row["outgoing"]["clean"]
                                   if 1e-8 < d["time_s"]-mark["time_s"] <= duration+1e-8])
            for condition, observations in row["outgoing"].items():
                if condition == "wrong_track" and not view["wrong_frames"]:
                    continue
                observed, selected = select(observations, mark["time_s"], window, width)
                # Older frozen exports predate the explicit 300/450/600 ms arms.
                if window in row["windows"][clock]:
                    assert len(observed) == row["windows"][clock][window]
                corrupted = set(view["wrong_frames"]).intersection(d["frame"] for d in observed)
                if condition == "wrong_track" and not corrupted:
                    continue
                fits, diagnostics = fit_tracks(row, problem, hard, selected)
                arms = {name: score(fit, row, truth, t, xyz, outgoing_t) for name, fit in fits.items()}
                arms.update(frozen=frozen_score, hard_incoming=hard_score)
                if fits["shared"].status == "accepted":
                    fitted_time = fits["shared"].time
                    if abs(fitted_time - mark["time_s"]) < 1e-8:
                        arms["at_shared_time"] = hard_score
                    else:
                        arms["at_shared_time"] = score(problem.hard_contact(fitted_time), row, truth, t, xyz, [])
                rows.append(dict(id=row["id"], region=row["region"], window=window, clock=clock,
                                 mark_error_ms=1000*(mark["time_s"]-truth["time_s"]), condition=condition,
                                 measured=len(observed), selected=len(selected),
                                 selected_span_ms=1000*(selected[-1]["time_s"]-selected[0]["time_s"]) if selected else 0.,
                                 corrupted=len(corrupted) if condition == "wrong_track" else 0,
                                 corrupted_selected=sum(d["frame"] in corrupted for d in selected)
                                 if condition == "wrong_track" else 0,
                                 diagnostics=diagnostics, arms=arms))
    return rows, parity


def distribution(values):
    return dict(n=len(values), p10_p25_p50_p75_p90=np.percentile(values, [10, 25, 50, 75, 90]).tolist())


def change(rows, baseline="frozen"):
    by_shot = defaultdict(list)
    for r in rows:
        a = r["arms"]
        delta = a["shared"]["landing_m"] - a[baseline]["landing_m"] if a["shared"]["status"] == "accepted" else 0.
        by_shot[r["id"]].append(delta)
    if not by_shot:
        return None
    views = np.array([v for series in by_shot.values() for v in series])
    shots = np.array([np.median(series) for series in by_shot.values()])
    def fraction(values):
        return dict(improved_25cm=float(np.mean(values < -.25)), worsened_25cm=float(np.mean(values > .25)),
                    delta_m=distribution(values))
    return dict(shots=fraction(shots), views=fraction(views))


def grouped_changes(rows, classifiers):
    groups = defaultdict(list)
    for row in rows:
        groups[classifiers(row)].append(row)
    return {k: change(group) for k, group in sorted(groups.items())}


def time_bucket(row):
    ms = abs(row["mark_error_ms"])
    if ms <= .001:
        return "exact"
    if ms <= 1000*DT/2:
        return "within_half_frame"
    if ms <= 1000*DT:
        return "half_to_one_frame"
    return "over_one_frame"


def error_bucket(row):
    error = row["arms"]["frozen"]["landing_m"]
    if error < .25:
        return "under_0.25m"
    if error < 1.:
        return "0.25_to_1m"
    return "at_least_1m"


def summarize(rows):
    accepted = [r for r in rows if r["arms"]["shared"]["status"] == "accepted"]
    matched = [r for r in accepted if all(r["arms"][arm]["status"] == "accepted" for arm in ARMS)]
    stats = {}
    for arm in ARMS:
        values = defaultdict(list)
        for r in matched:
            for metric, value in r["arms"][arm].items():
                if metric != "status":
                    values[metric].append(value)
        stats[arm] = dict(accepted=sum(r["arms"][arm]["status"] == "accepted" for r in rows),
                          matched_metrics={k: distribution(v) for k, v in values.items()})
    return dict(views=len(rows), matched=len(matched),
                measured_detections=distribution([r["measured"] for r in rows]),
                selected_detections=distribution([r["selected"] for r in rows]),
                selected_span_ms=distribution([r["selected_span_ms"] for r in rows]),
                timing_boundary=sum(r["diagnostics"].get("timing_boundary", False) for r in rows),
                two_converged_seeds=sum("seed_separation_m" in r["diagnostics"] for r in rows),
                ambiguous_seeds=sum(r["diagnostics"].get("seed_separation_m", 0.) > .25 and
                                    r["diagnostics"].get("seed_pixel_rms_gap", np.inf) < .25 and
                                    r["diagnostics"].get("seed_cost_gap", np.inf) < .5 for r in rows),
                arms=stats, eligible_with_fallback=change(rows), shared_accepted=change(accepted),
                compared_to_hard_incoming=change([r for r in accepted if r["arms"]["hard_incoming"]["status"] ==
                                                  "accepted"], "hard_incoming"),
                compared_at_shared_time=change([r for r in accepted if r["arms"]["at_shared_time"]["status"] ==
                                                "accepted"], "at_shared_time"),
                by_measured_count=grouped_changes(rows, lambda r: str(r["measured"])),
                by_timing_error=grouped_changes(rows, time_bucket),
                by_initial_error=grouped_changes(rows, error_bucket))


def cohort(examples, split, max_shots):
    obs = [row for row in jsonl(examples / f"{split}-observations.jsonl") if row["eligible"]]
    eligible = {row["id"] for row in obs}
    if max_shots:
        eligible = set(sorted(eligible, key=lambda shot: sha256(shot.encode()).digest())[:max_shots])
        obs = [row for row in obs if row["id"] in eligible]
    truth = {row["id"]: row for row in jsonl(examples / "shot-reference.jsonl") if row["id"] in eligible}
    keys = {key(row) for row in obs}
    ref = {key(row): row for row in jsonl(examples / f"{split}-view-reference.jsonl") if key(row) in keys}
    return [(row, ref[key(row)], truth[row["id"]]) for row in obs]


def config():
    magnus = json.loads((BOUNCE_PLANE / "magnus-results.json").read_text())
    anchor = json.loads((BOUNCE_PLANE / "results.json").read_text())
    return magnus["calibration"], 10., anchor["prior_sd"]["offset"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--clocks", choices=("exact", "jitter"), nargs="+", default=("exact", "jitter"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-shots", type=int)
    args = parser.parse_args()
    jobs = cohort(args.examples, args.split, args.max_shots)
    args.output.mkdir(parents=True, exist_ok=True)
    selected = defaultdict(list)
    parity = []
    fn = partial(evaluate, config=config(), clocks=args.clocks)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (
            args.output / "views.jsonl").open("w") as out:
        for i, (rows, result) in enumerate(pool.map(fn, jobs, chunksize=2), 1):
            for row in rows:
                write_line(out, row)
                selected["/".join(row[k] for k in ("clock", "condition", "window"))].append(row)
            if result is not None:
                parity.append(result)
            if i % 200 == 0:
                print(f"{i}/{len(jobs)} paired views", flush=True)
    matched_corruption = {}
    for clock in args.clocks:
        for name in WINDOWS:
            wrong = selected.get(f"{clock}/wrong_track/{name}", [])
            if wrong:
                keys = {key(r) for r in wrong}
                clean = [r for r in selected[f"{clock}/clean/{name}"] if key(r) in keys]
                matched_corruption[f"{clock}/{name}"] = dict(clean=change(clean), wrong_track=change(wrong))
    report = dict(split=args.split, eligible_views=len(jobs), eligible_shots=len({r[0]["id"] for r in jobs}),
                  identical_masked_baselines=len(parity),
                  frozen_jitter={k: distribution([r[k] for r in parity]) for k in ("path_m", "speed_kmh")}
                  if parity else {},
                  conditions={k: summarize(group) for k, group in sorted(selected.items())},
                  matched_corruption=matched_corruption)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Scored {len(jobs)} eligible views across {len(selected)} conditions", flush=True)


if __name__ == "__main__":
    main()
