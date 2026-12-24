"""Score unmarked Stage 2 inference on held-out simulation and CalTennis stereo."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil

import numpy as np

from benchmarks.trajectory.two_arc.ode_benchmark import class_name, rust_camera, speed_m_s


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def median(values):
    return float(np.median(values)) if len(values) else None


def speed_pair(samples, truth, limit):
    samples = [row for row in samples if row["time_s"] <= limit]
    if len(samples) < 3:
        return None
    time = [p["time_s"] for p in samples]
    if time[-1] - time[0] < 0.08:
        return None
    xyz = [p["position_m"] for p in samples]
    reference = np.stack([np.interp(time, truth["times_s"], p)
                          for p in np.asarray(truth["positions_m"]).T], axis=1)
    return 3.6 * speed_m_s(xyz, time), 3.6 * speed_m_s(reference, time)


def synthetic(dataset, split, predictions):
    stats = {}
    detailed = []
    for obs, truth, row in zip(lines(dataset / f"{split}-observations.jsonl"),
                               lines(dataset / f"{split}-reference.jsonl"), lines(predictions), strict=True):
        assert obs["id"] == truth["id"] == row["id"]
        paired = bool(obs["input"].get("outgoing_detections"))
        current = stats.setdefault("two_arc" if paired else "one_arc", Reporter())
        event = row["detected_bounce"]
        error = dict(method=row["method"], reason=row["reason"], profile=truth["launch_profile"],
                     detected=event is not None, spin_status=row["spin"]["status"])
        if event and paired:
            error["bounce_ms"] = 1000 * abs(event["time_s"] - truth["bounce_time_s"])
            error["event_within_frame"] = error["bounce_ms"] <= 1000 / obs["fps"]
        if row["refined_bounce_s"] is not None and paired:
            error["refined_ms"] = 1000 * abs(row["refined_bounce_s"] - truth["bounce_time_s"])
        if row["landing_m"] is not None:
            error["landing_m"] = float(np.linalg.norm(np.subtract(row["landing_m"][:2], truth["impact_m"][:2])))
        if row["incoming_span_s"] is not None:
            speeds = speed_pair(row["samples"], truth["incoming"],
                                min(row["incoming_span_s"][1], truth["bounce_time_s"]))
            if speeds is not None:
                error["speed_kmh"] = abs(speeds[0] - speeds[1])
        vi = np.array(truth["before_velocity_m_s"])
        left = np.array([-vi[1], vi[0]]) / np.hypot(*vi[:2])
        impact_rpm = float(left @ truth["before_spin_rad_s"][:2]) * 60 / (2*np.pi)
        launch_rpm = truth["spin_rad_s"][0] * 60 / (2*np.pi)
        neural_rpm = row["neural_spin_rad_s"][0] * 60 / (2*np.pi)
        error["neural_rpm"] = abs(neural_rpm - launch_rpm)
        error["neural_class_correct"] = class_name(neural_rpm) == class_name(launch_rpm)
        spin = row["spin"]
        if spin["class"] is not None:
            error["reported_class_correct"] = spin["class"] == class_name(impact_rpm)
        if spin["rpm"] is not None:
            error["reported_rpm"] = abs(spin["rpm"] - impact_rpm)
            error["sigma_rad_s"] = spin["sigma_top_rad_s"]
            error["within_2sigma"] = error["reported_rpm"] <= 2 * spin["sigma_top_rad_s"] * 60 / (2*np.pi)
        clean = truth["incoming_clean"] + truth["outgoing_clean"]
        current.add(error, clean, row["confidence"])
        detailed.append(dict(id=row["id"], paired=paired, fps=obs["fps"],
                             mount=obs.get("mount", "oblique" if obs.get("oblique") else "baseline"),
                             actual_stroke=truth["stroke"], predicted_stroke=row.get("stroke"),
                             target=truth.get("target"),
                             focal_px=obs["input"]["camera"]["focal_px"][0],
                             contact_occluded=truth.get("contact_occluded", False), **error))
    report = {name: stat.summary() for name, stat in stats.items()}
    for name, summary in report.items():
        selected = [r for r in detailed if r["paired"] == (name == "two_arc")]
        summary["by_mount"] = group_errors(selected, lambda r: r["mount"])
        summary["by_profile"] = group_errors(selected, lambda r: r["profile"])
        summary["by_target"] = group_errors(selected, lambda r: (r["target"] or {}).get("outcome"))
        if name == "two_arc":
            summary["by_contact"] = group_errors(
                selected, lambda r: "occluded" if r["contact_occluded"] else "ordinary")
    return report, detailed


def error_stats(rows, field):
    values = [r[field] for r in rows if field in r]
    return dict(n=len(values), median=median(values),
                p90=float(np.percentile(values, 90)) if values else None)


def group_errors(rows, key):
    """Keep reporting coverage next to conditional errors, including for short flights."""
    groups = {}
    for row in rows:
        label = key(row)
        if label is not None:
            groups.setdefault(label, []).append(row)
    report = {}
    for label, group in sorted(groups.items()):
        strokes = [r for r in group if r["actual_stroke"] and r["predicted_stroke"]]
        stats = dict(cases=len(group), ode=sum(r["method"] == "two_arc_ode" for r in group),
                     stroke_scored=len(strokes),
                     stroke_correct=sum(r["actual_stroke"] == r["predicted_stroke"] for r in strokes))
        for field in ("landing_m", "speed_kmh", "reported_rpm"):
            stats[field] = error_stats(group, field)
        report[label] = stats
    return report


def calibrate_spin(dataset, predictions, checkpoint, output, depth_anchor_sigma_m=None):
    metadata = read(checkpoint / "stage2.json")
    if depth_anchor_sigma_m is not None:
        if not math.isfinite(depth_anchor_sigma_m) or depth_anchor_sigma_m <= 0:
            raise ValueError("expected a positive finite depth anchor sigma")
        metadata["depth_anchor_sigma_m"] = depth_anchor_sigma_m
    if metadata["schema_version"] != 1 or metadata.get("spin_sigma_scale", 1.0) != 1.0:
        raise ValueError("use an uncalibrated Stage 2 checkpoint")
    _, rows = synthetic(dataset, "validation", predictions)
    ratios = []
    target = 0.95
    for row in rows:
        if "reported_rpm" in row:
            two_sigma_rpm = 2 * row["sigma_rad_s"] * 60 / (2 * np.pi)
            if not math.isfinite(two_sigma_rpm) or two_sigma_rpm <= 0:
                raise ValueError(f"invalid spin uncertainty on {row['id']}")
            ratios.append(row["reported_rpm"] / two_sigma_rpm)
    ratios.sort()
    rank = math.ceil((len(ratios) + 1) * target)
    if rank > len(ratios):
        raise ValueError("too few validation RPM reports for 95% calibration")
    scale = max(1.0, ratios[rank - 1])
    report = dict(
        split="validation", target_coverage=target, spin_sigma_scale=scale,
        rpm_reports=len(ratios), within_2sigma_before=sum(r <= 1.0 for r in ratios),
        within_2sigma_after=sum(r <= scale for r in ratios),
    )
    output.mkdir()
    shutil.copy2(checkpoint / "weights.bpk", output / "weights.bpk")
    metadata["spin_sigma_scale"] = scale
    (output / "stage2.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output / "spin-calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


class Reporter:
    def __init__(self):
        self.rows = []
        self.conf = Counter()

    def add(self, row, labels, scores):
        self.rows.append(row)
        self.conf.update((bool(clean), p >= 0.45) for clean, p in zip(labels, scores, strict=True))

    def summary(self):
        rows = self.rows
        fields = ("bounce_ms", "refined_ms", "landing_m", "speed_kmh", "reported_rpm", "neural_rpm")
        measures = {field: error_stats(rows, field) for field in fields}
        def tally(field):
            return dict(correct=sum(row.get(field, False) for row in rows),
                        scored=sum(field in row for row in rows))
        calibration = {}
        for low, high in ((0, 20), (20, 30), (30, 40)):
            entries = [row for row in rows if low <= row.get("sigma_rad_s", 40) < high]
            calibration[f"{low}-{high}_rad_s"] = dict(
                reports=len(entries), within_2sigma=sum(row["within_2sigma"] for row in entries),
                median_absolute_error_rpm=median([row["reported_rpm"] for row in entries]),
            )
        return dict(
            cases=len(rows), methods=Counter(row["method"] for row in rows),
            fallback=Counter(row["reason"] for row in rows if row["reason"] is not None),
            bounce_proposals=sum(r["detected"] for r in rows),
            within_one_frame=tally("event_within_frame"),
            spin_status=Counter(row["spin_status"] for row in rows),
            reported_spin_class=tally("reported_class_correct"),
            reported_within_2sigma=tally("within_2sigma"),
            rpm_calibration=calibration,
            neural_spin_class=tally("neural_class_correct"),
            clean_retained=dict(n=self.conf[True, True], total=self.conf[True, True] + self.conf[True, False]),
            wrong_rejected=dict(n=self.conf[False, False], total=self.conf[False, True] + self.conf[False, False]),
            **measures,
        )


def prepare_mar9(bundle, output):
    raw = read(bundle / "track.json")
    calib = read(bundle / "supplied.camera.json")
    assert raw["video_sha256"] == calib["video_sha256"]
    stereo = read(bundle / "results.json")
    replays = read(bundle / "pilot-flights.json")["mar9"]["flights"]
    outgoing = read(bundle / "outgoing-stereo.json")
    frames = raw["timestamps_s"]
    points = {p["frame"]: [p["x_px"], p["y_px"]] for p in raw["ball_track"]
              if p["provenance"] == "measured" and p["x_px"] is not None}
    camera = rust_camera(calib["camera"])
    camera["image_size_px"] = [raw["width"], raw["height"]]
    rows, labels = [], {}
    for i, flight in enumerate(replays):
        name = flight["id"]
        if name not in stereo["shots"]:
            continue
        hit = flight["contact_frame"]
        start = frames[hit]
        end = hit + int(1.80 * 60)
        if i + 1 < len(replays):
            end = min(end, replays[i+1]["contact_frame"] - 1)
        all_frames = range(hit + 1, min(end + 1, len(frames)))
        timeline = [{"frame": frame, "time_s": frames[frame] - start} for frame in all_frames]
        detections = [{"time_s": frames[frame] - start, "pixel": points[frame]}
                      for frame in all_frames if frame in points]
        rows.append(dict(id=name, input=dict(camera=camera, duration_s=frames[end] - start,
                                             detections=detections, score_frames=timeline)))
        before = stereo["shots"][name]["reference"]
        after = outgoing[name]["nominal_points"]
        labels[name] = dict(bounce=frames[flight["bounce_frame"]] - start,
                            incoming=[dict(time_s=frames[p["primary_frame"]]-start, xyz_m=p["xyz_m"]) for p in before],
                            outgoing=[dict(time_s=frames[int(f)]-start, xyz_m=p["xyz_m"]) for f,p in after.items()])
    output.mkdir(parents=True)
    with (output / "observations.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    (output / "stereo-labels.json").write_text(json.dumps(labels, indent=2) + "\n")


def stereo_score(labels, predictions):
    result = {}
    for row in lines(predictions):
        shot = labels[row["id"]]
        samples = {round(p["time_s"], 6): p for p in row["samples"]}
        event = row["detected_bounce"]
        result[row["id"]] = report = dict(method=row["method"], fallback=row["reason"],
            bounce_error_ms=1000 * (event["time_s"] - shot["bounce"]) if event else None,
            confidence_below_threshold=sum(p < 0.45 for p in row["confidence"]),
            spin=row["spin"]["class"])
        for arc in ("incoming", "outgoing"):
            matching = [(ref, samples[round(ref["time_s"], 6)]) for ref in shot[arc]
                        if round(ref["time_s"], 6) in samples]
            metric = dict(pairs=len(matching), reference_points=len(shot[arc]))
            if len(matching) >= 2:
                time = [ref["time_s"] for ref, _ in matching]
                xyz = [ref["xyz_m"] for ref, _ in matching]
                model = [pred["position_m"] for _, pred in matching]
                metric.update(path_rmse_m=float(np.sqrt(np.mean(np.square(np.subtract(xyz, model)).sum(axis=1)))),
                    stereo_kmh=3.6*speed_m_s(xyz, time), estimated_kmh=3.6*speed_m_s(model, time))
            report[arc] = metric
    return result


def prepare_ace(dataset, output):
    from benchmarks.trajectory.export_shot_model import COURT_OFFSET

    output.mkdir(parents=True)
    labels = {}
    with (output / "observations.jsonl").open("w") as stream:
        for folder in sorted((dataset / "data").glob("trajectory_*")):
            spin = np.unique(np.load(folder / "spin_class.npy", allow_pickle=False))
            if len(spin) != 1 or int(spin[0]) not in (1, 2):
                continue
            clock = np.load(folder / "times.npy", allow_pickle=False)
            raw = np.load(folder / "r_img.npy", allow_pickle=False)
            k = np.load(folder / "Mint.npy", allow_pickle=False)[:3, :3]
            ext = np.load(folder / "Mext.npy", allow_pickle=False)[:3]
            r, t = ext[:, :3], ext[:, 3]
            camera = rust_camera(dict(K=k, R=r, t=t - r @ COURT_OFFSET))
            size = 2 * k[:2, 2]
            camera["image_size_px"] = size.tolist()
            visible = (raw[:, 2] > 0) & (raw[:, :2] >= 0).all(1) & (raw[:, :2] < size).all(1)
            i = np.flatnonzero(visible)
            if len(i) < 2:
                continue
            times = clock - clock[0]
            points = [dict(time_s=float(times[j]), pixel=raw[j, :2].tolist()) for j in i]
            # The published hit-to-hit clip enters inference with no bounce marker.
            hits = np.load(folder / "hits.npy", allow_pickle=False).ravel()
            bounces = hits[(hits > clock[0]) & (hits <= clock[-1])] - clock[0]
            first_bounce = float(bounces.min()) if len(bounces) else None
            covered_event = (first_bounce is not None and (times[i] < first_bounce).sum() >= 6
                             and (times[i] > first_bounce).sum() >= 4)
            labels[folder.name] = dict(spin="topspin" if int(spin[0]) == 1 else "slice",
                bounce_s=first_bounce, covered_event=bool(covered_event), frame_s=float(np.median(np.diff(clock))))
            value = dict(id=folder.name, input=dict(camera=camera, duration_s=float(times[-1]), detections=points))
            stream.write(json.dumps(value, allow_nan=False) + "\n")
    (output / "labels.json").write_text(json.dumps(labels, indent=2) + "\n")


def score_ace(labels, predictions):
    method, spin, event = Counter(), Counter(), Counter()
    for row in lines(predictions):
        ref = labels[row["id"]]
        method[row["method"]] += 1
        predicted = row["detected_bounce"]
        if ref["covered_event"]:
            event["with_visible_support"] += 1
            event["proposed"] += predicted is not None
            if predicted is not None:
                event["within_one_frame"] += abs(predicted["time_s"] - ref["bounce_s"]) <= ref["frame_s"]
        elif ref["bounce_s"] is None:
            event["no_bounce"] += 1
            event["no_bounce_false_proposals"] += predicted is not None
        reported = row["spin"]["class"]
        if reported is not None:
            spin[f"{ref['spin']}_reported"] += 1
            spin[f"{ref['spin']}_correct"] += reported == ref["spin"]
        else:
            spin[f"{ref['spin']}_abstained"] += 1
    return dict(input="ACE broadcast annotation tracks", cases=sum(method.values()), methods=method,
                bounce=event, coarse_spin=spin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="op", required=True)
    fake = sub.add_parser("synthetic")
    fake.add_argument("dataset", type=Path)
    fake.add_argument("split", choices=("validation", "test"))
    fake.add_argument("predictions", type=Path)
    fake.add_argument("summary", type=Path)
    calibration = sub.add_parser("calibrate-spin", help="fit the spin interval scale on validation")
    calibration.add_argument("dataset", type=Path)
    calibration.add_argument("predictions", type=Path, help="uncalibrated validation predictions")
    calibration.add_argument("checkpoint", type=Path)
    calibration.add_argument("output", type=Path, help="new calibrated checkpoint directory")
    calibration.add_argument("--depth-anchor-sigma-m", type=float,
                             help="save the range prior used to make the validation predictions")
    real = sub.add_parser("prepare-mar9")
    real.add_argument("bundle", type=Path)
    real.add_argument("output", type=Path)
    real = sub.add_parser("score-stereo")
    real.add_argument("labels", type=Path)
    real.add_argument("predictions", type=Path)
    real.add_argument("summary", type=Path)
    ace = sub.add_parser("prepare-ace")
    ace.add_argument("dataset", type=Path)
    ace.add_argument("output", type=Path)
    ace_score = sub.add_parser("score-ace")
    ace_score.add_argument("labels", type=Path)
    ace_score.add_argument("predictions", type=Path)
    ace_score.add_argument("summary", type=Path)
    args = parser.parse_args()
    if args.op == "prepare-mar9":
        prepare_mar9(args.bundle, args.output)
        return
    if args.op == "prepare-ace":
        prepare_ace(args.dataset, args.output)
        return
    if args.op == "calibrate-spin":
        print(json.dumps(calibrate_spin(args.dataset, args.predictions, args.checkpoint, args.output,
                                        args.depth_anchor_sigma_m),
                         indent=2))
        return
    if args.op == "synthetic":
        report, detail = synthetic(args.dataset, args.split, args.predictions)
        args.summary.with_suffix(".rows.json").write_text(json.dumps(detail))
    elif args.op == "score-stereo":
        report = stereo_score(read(args.labels), args.predictions)
    else:
        report = score_ace(read(args.labels), args.predictions)
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    args.summary.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
