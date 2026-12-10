"""Verify the two-arc ODE refiner on held-out simulation and matched CalTennis stereo."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np


TAU = 2 * np.pi
BALL_RADIUS = 0.033
G = np.array([0.0, 0.0, -9.80665])
FPS = 60000 / 1001


def xyz_at(path, t):
    samples = np.asarray(path["positions_m"])
    return np.array([np.interp(t, path["times_s"], p) for p in samples.T])


def project(camera, point):
    q = np.asarray(camera["world_to_camera"]) @ (point - camera["position_m"])
    return q[:2] / q[2] * camera["focal_px"] + camera["principal_px"]


def measured(time_s, pixel, confidence):
    return dict(time_s=float(time_s), pixel=np.asarray(pixel).tolist(), confidence=confidence)


def exact_seed(ref, midpoint, camera):
    return dict(
        time_s=ref["bounce_time_s"], landing_xy_m=ref["impact_m"][:2],
        incoming_velocity_m_s=ref["before_velocity_m_s"],
        outgoing_velocity_m_s=ref["after_velocity_m_s"], spin_rad_s=ref["before_spin_rad_s"],
        depth_m=float(np.linalg.norm(xyz_at(ref["incoming"], midpoint) - camera["position_m"])),
    )


def seeded_cases(obs, ref, rng):
    camera = obs["input"]["camera"]
    before = obs["input"]["detections"]
    after = obs["input"].get("outgoing_detections", [])
    paired = bool(after)
    time_pre = [p["time_s"] for p, keep in zip(before, ref["incoming_clean"], strict=True) if keep]
    midpoint = (time_pre[0] + time_pre[-1]) * 0.5
    seed = exact_seed(ref, midpoint, camera)
    vi = np.asarray(seed["incoming_velocity_m_s"])
    heading = vi[:2] / np.linalg.norm(vi[:2])
    seed["spin_rad_s"] = [
        float(seed["spin_rad_s"][:2] @ np.array([-heading[1], heading[0]])),
        seed["spin_rad_s"][2],
    ]
    noisy_seed = dict(
        time_s=obs["input"].get("bounce", {}).get("time_s", ref["bounce_time_s"])
        + rng.normal(0, 0.015),
        landing_xy_m=(np.array(seed["landing_xy_m"]) + rng.normal(0, 0.85, 2)).tolist(),
        incoming_velocity_m_s=(vi * rng.uniform(0.85, 1.15) + rng.normal(0, 0.8, 3)).tolist(),
        outgoing_velocity_m_s=None,
        spin_rad_s=(np.array(seed["spin_rad_s"]) + rng.normal(0, [65, 50])).tolist(),
        depth_m=max(1., seed["depth_m"] + rng.normal(0, 1.15)),
    )
    truth = dict(profile=ref["launch_profile"], contact=ref["impact_m"],
                 time=ref["bounce_time_s"], incoming_velocity=ref["before_velocity_m_s"],
                 outgoing_velocity=ref["after_velocity_m_s"], spin_rpm=seed["spin_rad_s"][0] * 60 / TAU,
                 paths=[ref["incoming"], ref["outgoing"]], fps=obs["fps"], oblique=obs["oblique"])
    conditions = ("oracle_seed", "noisy_seed", "noisy_seed_300ms", "noisy_wasb") if paired else ("one_arc",)
    for variant in conditions:
        pixels = []
        for track, clean, path in [(before, ref["incoming_clean"], ref["incoming"]),
                                   (after, ref["outgoing_clean"], ref["outgoing"])]:
            arc = []
            for point, inlier in zip(track, clean, strict=True):
                t = point["time_s"]
                if inlier and variant == "oracle_seed":
                    arc.append(measured(t, project(camera, xyz_at(path, t)), 1.0))
                elif inlier:
                    arc.append(measured(t, point["pixel"], 0.95))
                elif variant == "noisy_wasb":
                    arc.append(measured(t, point["pixel"], 0.28))
            pixels.append(arc)
        launch = seed if variant == "oracle_seed" else noisy_seed
        ident = f"{variant}/{obs['id']}"
        case = dict(id=ident, views=[dict(camera=camera, incoming=pixels[0], outgoing=pixels[1])],
                    seed=launch)
        if variant == "noisy_seed_300ms":
            case["rebound_window_s"] = 0.3
        yield case, dict(truth, variant=variant, seed=launch)


def synthetic_fixtures(root, per_profile):
    rng = np.random.default_rng(4152)
    # Bounded deterministic reservoirs keep every launch profile represented.
    reservoirs, seen = defaultdict(list), Counter()
    with (root / "test-observations.jsonl").open() as a, (root / "test-reference.jsonl").open() as b:
        for obs, ref in zip(map(json.loads, a), map(json.loads, b), strict=True):
            assert obs["id"] == ref["id"]
            key = (ref["launch_profile"], bool(obs["input"].get("outgoing_detections")))
            seen[key] += 1
            quota = per_profile if key[1] else max(1, per_profile // 5)
            pool = reservoirs[key]
            if len(pool) < quota:
                pool.append((obs, ref))
            else:
                slot = rng.integers(seen[key])
                if slot < quota:
                    pool[slot] = (obs, ref)
    for key in sorted(reservoirs):
        for obs, ref in reservoirs[key]:
            yield from seeded_cases(obs, ref, rng)


def rust_camera(cal):
    k, r, t = (np.asarray(cal[key]) for key in ("K", "R", "t"))
    return dict(position_m=(-r.T @ t).tolist(), world_to_camera=r.tolist(),
                focal_px=k.diagonal()[:2].tolist(), principal_px=k[:2, 2].tolist(),
                image_size_px=[1920, 1088])


def pixel_ray(camera, pixel):
    xyz = np.r_[(np.asarray(pixel) - camera["principal_px"]) / camera["focal_px"], 1.]
    ray = np.asarray(camera["world_to_camera"]).T @ xyz
    return ray / np.linalg.norm(ray)


def view_seed(camera, pre, post, time):
    def extrapolate(rows):
        return np.array([1., 0.]) @ np.linalg.lstsq(
            np.column_stack((np.ones(len(rows)), [r["time_s"]-time for r in rows])),
            [r["pixel"] for r in rows], rcond=None)[0]

    ray = pixel_ray(camera, (extrapolate(pre[-3:]) + extrapolate(post[:3])) * 0.5)
    center = np.array(camera["position_m"])
    landing = center + ray * ((BALL_RADIUS - center[2]) / min(-0.01, ray[2]))
    landing[:2] = np.clip(landing[:2], [-5, -6], [29, 17])

    def velocity(track):
        lhs, rhs = [], []
        for row in track:
            ray = pixel_ray(camera, row["pixel"])
            perpendicular = np.eye(3) - np.outer(ray, ray)
            dt = row["time_s"] - time
            lhs.extend(dt * perpendicular)
            rhs.extend(perpendicular @ (center - landing - 0.5 * G * dt**2))
        return np.linalg.lstsq(lhs, rhs, rcond=None)[0]

    before, after = velocity(pre), velocity(post)
    mid_dt = 0.5 * (pre[0]["time_s"] + pre[-1]["time_s"]) - time
    depth = np.linalg.norm(landing + before * mid_dt + 0.5 * G * mid_dt**2 - center)
    return dict(time_s=time, landing_xy_m=landing[:2].tolist(), incoming_velocity_m_s=before.tolist(),
                outgoing_velocity_m_s=after.tolist(), spin_rad_s=[0.0, 0.0], depth_m=float(depth))


def stereo_fixtures(marks_dir):
    # Use the same triangulator and pixel interpolation as the reviewed stereo pilot.
    from benchmarks.trajectory.run_stereo import secondary_pixel, triangulate
    from snufspin.calibration import Camera, Intrinsics

    incoming = json.loads((marks_dir.parent / "mar9-stereo-marks.json").read_text())
    outgoing = json.loads((marks_dir / "mar9-outgoing-marks.json").read_text())
    primary, secondary = (rust_camera(outgoing[key]) for key in ("primary_camera", "secondary_camera"))
    cameras = tuple(Camera(Intrinsics(outgoing[key]["K"], outgoing[key]["distortion"]),
                           outgoing[key]["R"], outgoing[key]["t"])
                    for key in ("primary_camera", "secondary_camera"))
    offset = outgoing["secondary_minus_primary_s"]

    for pre, post in zip(incoming["shots"], outgoing["shots"], strict=True):
        assert pre["id"] == post["id"]
        bounce_frame = post["primary_bounce_frame"]
        reference_frame, reference_abs, *_ = post["primary"][0]
        t0 = reference_abs + (bounce_frame - reference_frame) / FPS
        pre_primary = [(frame, (frame - bounce_frame) / FPS + t0, x, y)
                       for frame, x, y in pre["primary_marks"]]
        post_primary = post["primary"]
        pre_secondary = [(frame, incoming["secondary_timestamps_s"][str(frame)], x, y)
                         for frame, x, y in pre["secondary_marks"]]
        post_secondary = post["secondary"]
        primary_view = dict(camera=primary,
                            incoming=[measured(ts - t0, [x, y], 1.0) for _, ts, x, y in pre_primary],
                            outgoing=[measured(ts - t0, [x, y], 1.0) for _, ts, x, y in post_primary])
        # All secondary marks remain scorer-only for the single-view fit.
        references = []
        for main, other in [(pre_primary, pre_secondary), (post_primary, post_secondary)]:
            aux = [(i, x, y) for i, _, x, y in other]
            stamps = {i: ts for i, ts, _, _ in other}
            matched = []
            for _, ts, x, y in main:
                pixel, _ = secondary_pixel(ts + offset, aux, stamps)
                if pixel is not None:
                    point, _ = triangulate(cameras, ([x, y], pixel))
                    if point is not None:
                        matched.append(dict(time=ts-t0, xyz=point.tolist()))
            references.append(matched)
        seed = view_seed(primary, primary_view["incoming"], primary_view["outgoing"], 0.0)
        ident = f"caltennis/{pre['id']}"
        yield dict(id=ident, views=[primary_view], seed=seed), dict(
            variant="caltennis", name=pre["id"], stereo=references, seed=seed)


def class_name(rpm):
    return "topspin" if rpm > 300 else "slice" if rpm < -300 else "flat"


def samples_rmse(samples, targets):
    return float(np.sqrt(np.mean([np.sum((np.array(p["position_m"]) - target)**2)
                                  for p, target in zip(samples, targets, strict=True)])))


def speed_m_s(positions, timestamps):
    return np.linalg.norm(np.diff(positions, axis=0), axis=1).sum() / (timestamps[-1] - timestamps[0])


def stereo_metrics(result, reference):
    record = dict(shot=reference["name"], fallback=result.get("reason"),
                  spin=result.get("fit", {}).get("spin", result.get("spin")))
    for arc, truth in zip(("incoming", "outgoing"), reference["stereo"], strict=True):
        by_time = {round(s["time_s"], 8): s for s in result.get("fit", {}).get(arc, [])}
        matched = [(p, by_time[round(p["time"], 8)]) for p in truth if round(p["time"], 8) in by_time]
        info = dict(stereo_pairs=len(truth), matched=len(matched))
        if len(matched) >= 2:
            points, samples = zip(*matched)
            order = sorted(zip(points, samples), key=lambda pair: pair[0]["time"])
            pts, samples = zip(*order)
            times = [p["time"] for p in pts]
            xyz = [p["xyz"] for p in pts]
            info.update(rmse_m=samples_rmse(samples, xyz),
                        stereo_kmh=3.6 * speed_m_s(xyz, times),
                        fit_kmh=3.6 * speed_m_s([p["position_m"] for p in samples], times))
        record[arc] = info
    return record


def evaluate_synthetic(result, truth):
    seed = truth["seed"]
    row = dict(variant=truth["variant"], profile=truth["profile"], fps=truth["fps"],
               oblique=truth["oblique"], fallback=result.get("reason"),
               seed_landing_m=float(np.linalg.norm(np.subtract(seed["landing_xy_m"], truth["contact"][:2]))),
               seed_incoming_m_s=float(np.linalg.norm(np.subtract(seed["incoming_velocity_m_s"],
                                                                  truth["incoming_velocity"]))))
    fit = result.get("fit")
    if fit is None:
        return dict(row, spin_status="abstain")
    spin = fit["spin"]
    row.update(landing_m=float(np.linalg.norm(np.subtract(fit["contact_m"], truth["contact"]))),
               time_ms=1000*abs(fit["time_s"] - truth["time"]),
               incoming_m_s=float(np.linalg.norm(np.subtract(fit["incoming_velocity_m_s"], truth["incoming_velocity"]))),
               outgoing_m_s=float(np.linalg.norm(np.subtract(fit["outgoing_velocity_m_s"], truth["outgoing_velocity"]))),
               spin_status=spin["status"], sigma_top_rad_s=spin["sigma_top_rad_s"])
    if spin["class"] is not None:
        row["class_correct"] = spin["class"] == class_name(truth["spin_rpm"])
    if spin["rpm"] is not None:
        row["spin_abs_rpm"] = abs(spin["rpm"] - truth["spin_rpm"])
        row["spin_within_2_sigma"] = row["spin_abs_rpm"] <= 2 * spin["sigma_top_rad_s"] * 60 / TAU
    for arc, path in zip(("incoming", "outgoing"), truth["paths"], strict=True):
        samples = fit[arc]
        measured_times = [p["time_s"] for p in samples]
        row[arc+"_path_m"] = samples_rmse(samples, [xyz_at(path, t) for t in measured_times])
    row["outgoing_support_ms"] = 1000 * (fit["outgoing"][-1]["time_s"] - fit["outgoing"][0]["time_s"])
    return row


def summarize(rows):
    keys = ("seed_landing_m", "landing_m", "time_ms", "seed_incoming_m_s", "incoming_m_s",
            "outgoing_m_s", "incoming_path_m", "outgoing_path_m", "outgoing_support_ms", "spin_abs_rpm")
    accepted = [r for r in rows if r["fallback"] is None]
    medians = {key: float(np.median([row[key] for row in accepted if key in row]))
               for key in keys if any(key in row for row in accepted)}
    medians.update(cases=len(rows), accepted=len(accepted),
                   fallback=Counter(r["fallback"] for r in rows if r["fallback"] is not None),
                   spin=Counter(r["spin_status"] for r in rows),
                   spin_class_correct=sum(r.get("class_correct", False) for r in rows),
                   spin_rpm_within_2_sigma=sum(r.get("spin_within_2_sigma", False) for r in rows))
    return medians


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-profile", type=int, default=40)
    parser.add_argument("--stereo-marks", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    fixtures = list(synthetic_fixtures(args.dataset, args.per_profile))
    if args.stereo_marks:
        fixtures.extend(stereo_fixtures(args.stereo_marks))
    cases = [case for case, _ in fixtures]
    references = {case["id"]: reference for case, reference in fixtures}
    (args.output / "cases.json").write_text(json.dumps(cases, allow_nan=False))
    output = args.output / "fits.json"
    start = perf_counter()
    subprocess.run([args.binary, "refine-two-arc-ode", args.output / "cases.json", output], check=True)
    fit_seconds = perf_counter() - start
    fits = json.loads(output.read_text())
    assert len(fits) == len(cases)
    groups = defaultdict(list)
    stereo, metrics = [], []
    for result in fits:
        truth = references[result["id"]]
        if truth["variant"] == "caltennis":
            stereo.append(stereo_metrics(result, truth))
        else:
            row = evaluate_synthetic(result, truth)
            groups[row["variant"]].append(row)
            metrics.append(dict(id=result["id"], **row))
    summary = dict(cases=len(cases), batch_seconds=fit_seconds,
                   synthetic={key: summarize(rows) for key, rows in groups.items()},
                   noisy_seed_by_profile={profile: summarize([r for r in groups["noisy_seed"] if r["profile"] == profile])
                                          for profile in sorted({r["profile"] for r in groups["noisy_seed"]})},
                   caltennis=stereo)
    (args.output / "metrics.json").write_text(json.dumps(metrics, allow_nan=False))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
