"""Matched AD validation audit of rebound windows and proposed bounce constraints.

Reference data enters scoring only. Input observations must end before the next
hit/bounce (as the AD exporter does), or supply an observed outgoing_stop_time_s.
This experiment does not change the deployed Rust policy.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .ad_examples import jsonl
from .benchmark import config
from .fit import BouncePolicy, IncomingProblem, ReboundProblem, XY_MIN, XY_MAX, integrate, select


POLICIES = {"weak": BouncePolicy(.001, 20.), "heading8": BouncePolicy(1., 8.),
            "heading8_bounds": BouncePolicy(1., 8., True)}
WINDOWS = ("150", "300", "450", "600")


def shared(problem, outgoing, policy, width):
    xy = problem.frozen.at(problem.marked)[0][:2]
    seeds = [xy]
    external = outgoing.xy_seed(problem.marked)
    if external is not None:
        seeds.append(np.clip(external, XY_MIN, XY_MAX))
    fits = [r for seed in seeds if (r := problem.shared(outgoing, seed, policy)) is not None]
    if len(fits) == 2:
        a, b = fits
        if (np.linalg.norm(a[0].rebound.xy-b[0].rebound.xy) > .25 and abs(a[1]-b[1]) < .5
                and max(abs(a[2][k]-b[2][k]) for k in a[2]) < .25):
            return None
    result = min(fits, key=lambda r: r[1]) if fits else None
    if result is not None and result[2]["outgoing_px"] > max(3., width/240.):
        return None
    return result


def evaluate(row, clock):
    # Deliberately accepts no reference trajectory or impact labels.
    problem = IncomingProblem(row, row["marks"][clock], config())
    width = row["camera"]["image_size_px"][0]
    results = []
    for window in WINDOWS:
        _, chosen = select(row["outgoing"]["clean"], problem.marked, window, width,
                           stop_time=row.get("outgoing_stop_time_s"))
        out = ReboundProblem(row["camera"], chosen, problem.drag) if len(chosen) >= 4 else None
        for name, policy in POLICIES.items():
            result = shared(problem, out, policy, width) if out is not None else None
            fit = result[0] if result is not None else problem.frozen_fit
            point, before = fit.incoming.at(fit.time)
            rebound = fit.rebound
            after = rebound.velocity if rebound is not None else None
            h = np.linalg.norm(before[:2])
            forward = before[:2] @ after[:2] / max(h, 1e-8) if after is not None else None
            side = (before[0]*after[1]-before[1]*after[0])/max(h, 1e-8) if after is not None else None
            results.append(dict(id=row["id"], region=row["region"], window=window, policy=name,
                                accepted=result is not None, selected=len(chosen),
                                span_ms=1000*(chosen[-1]["time_s"]-chosen[0]["time_s"]) if chosen else 0.,
                                time_s=float(fit.time), contact=point.tolist(), before=before.tolist(),
                                after=None if after is None else after.tolist(),
                                heading_deg=None if after is None else float(np.degrees(np.arctan2(side, forward))),
                                ratios=None if after is None else [float(forward/max(h, 1e-8)),
                                    float(side/(.35*h+1.5)), float(after[2]/max(abs(before[2]), 1e-8))],
                                timing_boundary=result[3] if result is not None else None,
                                outgoing_px=result[2]["outgoing_px"] if result is not None else None))
    return results


def median(rows, field):
    values = [r[field] for r in rows if r.get(field) is not None]
    return float(np.median(values)) if values else None


def summarize(rows):
    report = {}
    baseline = {(r["id"], r["region"]): r for r in rows
                if r["window"] == "150" and r["policy"] == "weak" and r["accepted"]}
    for window in WINDOWS:
        for policy in POLICIES:
            group = [r for r in rows if r["window"] == window and r["policy"] == policy]
            accepted = [r for r in group if r["accepted"]]
            common = [r for r in accepted if (r["id"], r["region"]) in baseline]
            paired = [baseline[r["id"], r["region"]] for r in common]
            fields = ("outgoing_vector_error_kmh", "landing_error_m", "incoming_vector_error_kmh")
            report[f"{policy}/{window}"] = dict(views=len(group), accepted=len(accepted),
                physical_shots=len({r["id"] for r in group}),
                selected_median=median(group, "selected"), span_ms_median=median(group, "span_ms"),
                landing_with_fallback_median=median(group, "landing_error_m"),
                accepted_medians={k: median(accepted, k) for k in fields},
                timing_boundary=sum(bool(r["timing_boundary"]) for r in accepted),
                velocity_boundary=sum(bool(r.get("velocity_boundary")) for r in accepted),
                common_with_weak150=len(common),
                paired_medians={k: dict(baseline=median(paired, k), candidate=median(common, k)) for k in fields})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-shots", type=int, default=96)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--clock", choices=("exact", "jitter"), default="jitter")
    args = parser.parse_args()
    observations = [r for r in jsonl(args.examples / "validation-observations.jsonl") if r["eligible"]]
    ids = set(sorted({r["id"] for r in observations}, key=lambda s: sha256(s.encode()).digest())[:args.max_shots])
    observations = [r for r in observations if r["id"] in ids]
    references = {r["id"]: r for r in jsonl(args.examples / "shot-reference.jsonl") if r["id"] in ids}
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(partial(evaluate, clock=args.clock), observations)):
            rows.extend(result)
            if (i+1) % 30 == 0:
                print(f"Fitted {i+1}/{len(observations)} views", flush=True)
    bounds = []
    model_error = {window: [] for window in WINDOWS}
    for reference in references.values():
        vi, vo = reference["before"]["velocity_m_s"], reference["after"]["velocity_m_s"]
        if vi is None or vo is None:
            continue
        vi, vo = np.array(vi), np.array(vo)
        h = np.linalg.norm(vi[:2])
        f = vi[:2] @ vo[:2]/max(h, 1e-8)
        side = (vi[0]*vo[1]-vi[1]*vo[0])/max(h, 1e-8)
        bounds.append(dict(forward=.25*h <= f <= 1.05*h, lateral=abs(side) <= .35*h+1.5,
                           vertical=.40*abs(vi[2]) <= vo[2] <= .95*abs(vi[2]),
                           turn_deg=float(np.degrees(np.arctan2(abs(side), f)))))
        track = reference["outgoing"]
        t = np.array(track["times_s"])
        xyz = np.array(track["positions_m"])
        for window in WINDOWS:
            keep = (t > reference["time_s"]+.04) & (t <= reference["time_s"]+int(window)/1000.)
            if keep.sum() < 3:
                continue
            # Scorer-only diagnostic: force-model mismatch with true outgoing launch velocity.
            predicted = np.r_[reference["xy_m"], .033] + integrate(vo, t[keep]-reference["time_s"], config()[0]["drag"])
            model_error[window].append(float(np.sqrt(np.mean(np.sum((predicted-xyz[keep])**2, axis=1)))))
    for row in rows:
        ref = references[row["id"]]
        row["landing_error_m"] = float(np.linalg.norm(np.array(row["contact"][:2])-ref["xy_m"]))
        for field, target, name in (("before", "before", "incoming"), ("after", "after", "outgoing")):
            truth = ref[target]["velocity_m_s"]
            row[f"{name}_vector_error_kmh"] = (None if row[field] is None or truth is None else
                                               float(3.6*np.linalg.norm(np.array(row[field])-truth)))
        r = row["ratios"]
        row["velocity_boundary"] = bool(r is not None and row["policy"] == "heading8_bounds" and
            (min(r[0]-.25, 1.05-r[0], 1.-abs(r[1]), r[2]-.40, .95-r[2]) < .005))
    report = dict(clock=args.clock, policies={k: asdict(v) for k,v in POLICIES.items()},
                  arms=summarize(rows),
                  reference_bounds=dict(shots=len(bounds), violations={k: sum(not b[k] for b in bounds)
                      for k in ("forward", "lateral", "vertical")},
                      turn_percentiles_deg=np.percentile([b["turn_deg"] for b in bounds], [50,90,95,99,100]).tolist()),
                  drag_only_reference_path_rmse_median_m={k: float(np.median(v)) if v else None for k,v in model_error.items()})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"rows.jsonl").write_text(''.join(json.dumps(r, allow_nan=False)+'\n' for r in rows))
    (args.output/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
