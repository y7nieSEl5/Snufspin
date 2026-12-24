"""Run in the staged bounce-plane directory after run.sh, on frozen validation curves."""
import csv
import json
from pathlib import Path

import numpy as np

from refinement import Curve, direction, estimate
from score import frame_times, incoming, load_rows, metrics, visible_event


def quantiles(values):
    return dict(zip(("p50", "p90"), np.percentile(values, (50, 90)).tolist()))


def fit_view(row, track, contact, prior):
    curve = Curve(row[track])
    t, p, truth = incoming(row, curve)
    origin = np.asarray(row["camera"]["position_m"])
    u = direction(p, origin, "offset")
    # Orthogonal residual is fixed. Least squares therefore reduces to fitting
    # the scalar residual along each predicted unit bearing.
    radial = np.sum((truth - p) * u, axis=1)
    tc = t - t.mean()
    intercept = radial.mean()
    slope = tc @ radial / (tc @ tc)
    offsets = dict(baseline=np.zeros(len(t)), constant=np.full(len(t), intercept),
                   linear=intercept + slope * tc, per_frame=radial)
    lower = 1e-6 - np.linalg.norm(p-origin, axis=1)
    offsets["constant"][:] = max(intercept, lower.max())
    offsets["per_frame"] = np.maximum(radial, lower)
    constrained = np.any(offsets["linear"] < lower)
    if constrained:
        # At the constrained optimum one or more frame ranges touch the bound.
        # On each active line solve a scalar least-squares problem over its feasible interval.
        candidates = []
        for i in range(len(t)):
            x = tc - tc[i]
            bound = lower - lower[i]
            lo = np.max(bound[x > 0] / x[x > 0], initial=-np.inf)
            hi = np.min(bound[x < 0] / x[x < 0], initial=np.inf)
            if lo <= hi:
                b = np.clip(x @ (radial-lower[i]) / (x @ x), lo, hi)
                fit = lower[i] + b*x
                candidates.append((np.sum((fit-radial)**2), b, fit))
        _, slope, offsets["linear"] = min(candidates, key=lambda c: c[0])
    eligible = bool(row["supported"]) and visible_event(row, curve, contact)
    if eligible:
        te, st = frame_times(row["id"], contact["time"])["jitter"]
        offset = estimate(curve, origin, te, "offset", prior, st, True)
        if offset is None or min(np.linalg.norm(p-origin, axis=1).min(),
                                 np.linalg.norm(curve.at(te)[0]-origin)) + offset <= 0:
            offset = 0.
        offsets["soft"] = np.full(len(t), offset)
    result = dict(shot=row["id"], region=row["region"], track=track, eligible=eligible,
                  frames=len(t), offset_m=offsets["constant"][0], slope_m_s=slope, bounded_linear=bool(constrained))
    for name, offset in offsets.items():
        assert np.all(np.linalg.norm(p-origin, axis=1) + offset > 0)
        scores = metrics(p + offset[:, None] * u, truth, t[-1]-t[0], None, None)
        for metric, value in scores.items():
            result[name+"_"+metric] = value
    # Independent identity for the reduction in per-view 3D mean squared error.
    if not constrained and intercept >= lower.max():
        np.testing.assert_allclose(result["constant_path_m"]**2 - result["linear_path_m"]**2,
                               slope**2 * np.mean(tc**2), atol=1e-10)
    assert result["linear_path_m"] <= result["constant_path_m"] + 1e-9
    if eligible:
        assert result["constant_path_m"] <= result["soft_path_m"] + 1e-9
    return result


def summarize(rows):
    arms = ["baseline","constant","linear","per_frame"]
    if all(r["eligible"] for r in rows):
        arms.insert(1, "soft")
    result = dict(views=len(rows), shots=len({r["shot"] for r in rows}),
                  frames=sum(r["frames"] for r in rows), bounded_linear=sum(r["bounded_linear"] for r in rows),
                  abs_slope_m_s=quantiles([abs(r["slope_m_s"]) for r in rows]))
    for arm in arms:
        result[arm] = {metric:quantiles([r[arm+"_"+metric] for r in rows])
                       for metric in ("path_m","speed_kmh")}
    for a,b in zip(arms, arms[1:]):
        gain = np.array([r[a+"_path_m"]-r[b+"_path_m"] for r in rows])
        result[a+"_to_"+b] = dict(median_paired_gain_m=float(np.median(gain)),
                                   fraction_gain_over_25cm=float(np.mean(gain > 0.25)))
    return result


def main():
    contacts = json.loads(Path("contacts.json").read_text())
    prior = json.loads(Path("results.json").read_text())["prior_sd"]["offset"]
    rows = [fit_view(r, track, contacts[r["id"]], prior) for r in load_rows("validation")
            for track in ("raw","supported") if r[track]]
    with open("depth-oracle-views.csv","w") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    report = {}
    for track in ("raw","supported"):
        subset = [r for r in rows if r["track"] == track]
        report[track] = summarize(subset)
        if track == "supported":
            report["anchor_eligible"] = summarize([r for r in subset if r["eligible"]])
        original = json.loads(Path("validation-evaluation.json").read_text())["aggregate"]
        target = original["observed_interval_diagnostic" if track=="raw" else "supported"]["path_rmse_m"]
        assert target["count"] == len(subset)
        for q in ("p50","p90"):
            assert abs(report[track]["baseline"]["path_m"][q]-target[q]) < 0.001
    Path("depth-oracle.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
