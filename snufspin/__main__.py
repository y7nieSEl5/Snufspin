import argparse
from dataclasses import asdict
import json
import subprocess
from pathlib import Path

from .court_commands import add_court_commands, run_court_command
from .evaluation import evaluate_review
from .overlay import render_overlay
from .pipeline import MetricPoint, MetricTrack, Shot, ShotLabels, analyze, load_or_track_players, summarize_speed
from .repair import interpolate_short_gaps
from .tennis_vision import import_ball_track
from .tracking import BallPoint, read_ball_track
from .tracknet import run_tracknet
from .wasb import run_wasb
from .video import probe_video


def read_shot(data: dict) -> Shot:
    fields = dict(data)
    labels = fields.pop("labels", None)
    if labels is not None:
        labels = dict(labels)
        spin = labels.get("spin")
        if spin is not None:
            if not isinstance(spin, list) or not all(isinstance(tag, str) for tag in spin):
                raise ValueError("spin must be an array of labels or null")
            labels["spin"] = tuple(spin)
        labels = ShotLabels(**labels)

    track = fields.pop("metric_track", None)
    if track is not None:
        track = MetricTrack(track["method"], tuple(MetricPoint(**point) for point in track["samples"]))
    return Shot(**fields, labels=labels, metric_track=track)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python3 -m snufspin")
    commands = parser.add_subparsers(dest="command", required=True)
    from .rally.runner import add_command
    add_command(commands)
    probe = commands.add_parser("probe", help="show frame indexes and timestamps")
    probe.add_argument("video", type=Path)
    review = commands.add_parser("analyze", help="produce per-shot labels and speed summaries")
    review.add_argument("video", type=Path)
    review.add_argument("--observations", type=Path, required=True)
    review.add_argument("--players", type=Path, help="optional cached player track for shot analysis")
    review.add_argument("--calibration", type=Path, help="calibration used to generate --players")
    review.add_argument("--ball-track", type=Path, help="use a cached ball track with these shot observations")
    overlay = commands.add_parser("render", help="draw a cached ball track onto the video")
    overlay.add_argument("video", type=Path)
    overlay.add_argument("--ball-track", type=Path, required=True)
    overlay.add_argument("--output", type=Path, required=True)
    analysis = commands.add_parser("render-analysis", help="review a shot-model prediction on its source video")
    analysis.add_argument("video", type=Path)
    analysis.add_argument("--input", required=True, type=Path, help="shot-model input JSON with score_frames")
    analysis.add_argument("--prediction", required=True, type=Path)
    analysis.add_argument("--output", required=True, type=Path)
    analysis.add_argument("--html", action="store_true")
    analysis.add_argument("--debug-detections", action="store_true",
                          help="show raw ball detections as unconnected white dots")
    upstream = commands.add_parser("import-tennis-vision", help="convert a tennis-vision upstream.npz ball track")
    upstream.add_argument("video", type=Path)
    upstream.add_argument("artifact", type=Path)
    evaluation = commands.add_parser("evaluate-track", help="evaluate ball positions on reviewed frames")
    evaluation.add_argument("video", type=Path)
    evaluation.add_argument("--ball-track", type=Path, required=True)
    evaluation.add_argument("--review", type=Path, required=True)
    repair = commands.add_parser("interpolate-track", help="experimentally fill short bracketed gaps")
    repair.add_argument("video", type=Path)
    repair.add_argument("--ball-track", type=Path, required=True)
    repair.add_argument("--max-gap-s", type=float, default=0.15)
    tracking = commands.add_parser(
        "track", aliases=["track-wasb"], help="run the pinned WASB Tennis tracker at stride 1",
    )
    tracking.add_argument("video", type=Path)
    sources = tracking.add_mutually_exclusive_group()
    sources.add_argument("--upstream", type=Path, help="pinned WASB checkout (default: data/wasb/WASB-SBDT)")
    sources.add_argument("--model-source", type=Path, help="explicitly use the legacy TrackNet model")
    tracking.add_argument("--weights", type=Path, help="checkpoint (default: data/wasb/wasb_tennis_best.pth.tar)")
    tracking.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    tracking.add_argument("--threads", type=int, default=4)
    tracking.add_argument("--save-candidates", type=Path,
                          help="also export WASB blobs and weak peaks before online selection")
    tracking.add_argument("--recover-weak", type=float, metavar="MIN_PEAK",
                          help="experimental WASB gap recovery, peak floor 0.10 to 0.50")
    players = commands.add_parser("track-players", help="track calibrated on-court players")
    players.add_argument("video", type=Path)
    players.add_argument("--calibration", type=Path, required=True)
    players.add_argument("--mode", choices=("auto", "singles", "doubles"), help="default: auto")
    players.add_argument("--near-slots", type=int, choices=(1, 2))
    players.add_argument("--far-slots", type=int, choices=(1, 2))
    players.add_argument("--cache", type=Path, help="reuse or write a players.json sidecar")
    players.add_argument("--weights", type=Path, default=Path("data/players/yolo11m-pose.pt"))
    players.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    players.add_argument("--image-size", type=int, default=1920)
    players.add_argument("--batch-size", type=int, default=1)
    context = commands.add_parser("player-context", help="summarize positions and optional ball cues")
    context.add_argument("video", type=Path)
    context.add_argument("--players", type=Path, required=True)
    context.add_argument("--calibration", type=Path, required=True)
    context.add_argument("--ball-track", type=Path)
    context.add_argument("--rally-id", help="clip ID for infer-rallies (default: video SHA-256)")
    inspection = commands.add_parser("review-players", help="inspect poses and a court minimap together")
    inspection.add_argument("video", type=Path)
    inspection.add_argument("--players", type=Path, required=True)
    inspection.add_argument("--calibration", type=Path, required=True)
    inspection.add_argument("--review-dir", type=Path, required=True)
    inspection.add_argument("--frame", type=int, action="append", help="exact frame index, repeatable")
    inspection.add_argument("--samples", type=int, default=7)
    flight = commands.add_parser("fit-flight", help="fit a gravity-only 3D arc over one airborne interval")
    flight.add_argument("video", type=Path)
    flight.add_argument("--ball-track", type=Path, required=True)
    flight.add_argument("--calibration", type=Path, required=True)
    flight.add_argument("--start-frame", type=int, required=True)
    flight.add_argument("--end-frame", type=int, required=True)
    add_court_commands(commands)
    args = parser.parse_args()
    if args.command == "analyze-rally":
        from .rally.runner import run
        try:
            run(args)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            parser.exit(1, f"snufspin: {error}\n")
        return
    if args.command in ("track", "track-wasb") and args.model_source is not None and args.weights is None:
        parser.error("--model-source requires explicit TrackNet --weights")

    if args.command in ("track", "track-wasb") and args.model_source and args.recover_weak is not None:
        parser.error("--recover-weak requires WASB")
    if args.command in ("track", "track-wasb") and args.model_source and args.save_candidates:
        parser.error("--save-candidates requires WASB")

    slot_counts = None
    if args.command == "track-players" and (args.near_slots is not None or args.far_slots is not None):
        if args.mode is not None or args.near_slots is None or args.far_slots is None:
            parser.error("use --near-slots and --far-slots together, without --mode")
        slot_counts = dict(near=args.near_slots, far=args.far_slots)
    if args.command == "analyze" and (args.players is None) != (args.calibration is None):
        parser.error("use --players and --calibration together")

    try:
        video = probe_video(args.video)
        player_frames = ()
        if args.command in ("calibrate-court", "import-caltennis", "review-court"):
            run_court_command(video, args, parser)
            return
        if args.command == "track-players":
            report = load_or_track_players(
                video, args.calibration, cache=args.cache,
                mode="custom" if slot_counts is not None else args.mode or "auto",
                slot_counts=slot_counts, weights=args.weights, device=args.device,
                image_size=args.image_size, batch_size=args.batch_size,
            )
            print(json.dumps(report, separators=(",", ":"), allow_nan=False))
            return
        if args.command in ("player-context", "review-players") or (args.command == "analyze" and args.players):
            from .calibration import read_calibration
            from .players import read_players
            from .tracking import file_sha256

            calibration = read_calibration(video, json.loads(args.calibration.read_text()))
            players = json.loads(args.players.read_text())
            player_frames = tuple(read_players(video, players, file_sha256(args.calibration)))
            players["frames"] = player_frames
            if args.command == "review-players":
                from .court_commands import sample_indices
                from .player_review import review_players

                indexes = args.frame or sample_indices(video, args.samples)
                review_players(video, players, indexes, args.review_dir)
                return
            if args.command == "player-context":
                from .player_context import player_context

                points = read_ball_track(video, json.loads(args.ball_track.read_text())) if args.ball_track else ()
                report = player_context(players, calibration.camera, points, rally_id=args.rally_id)
                print(json.dumps(report, separators=(",", ":"), allow_nan=False))
                return
        if args.command == "fit-flight":
            from .calibration import read_calibration
            from .flight import fit_flight

            calibration = read_calibration(video, json.loads(args.calibration.read_text(encoding="utf-8")))
            if calibration.camera is None:
                raise ValueError("fit-flight requires a full camera calibration with K, R and t")
            ball_report = json.loads(args.ball_track.read_text(encoding="utf-8"))
            points = read_ball_track(video, ball_report)
            fit = fit_flight(video, calibration.camera, points, args.start_frame, args.end_frame)
            report = {
                **fit.diagnostics,
                "video_sha256": ball_report["video_sha256"],
                "metric_track": asdict(fit.track) if fit.track is not None else None,
                "speed": summarize_speed(video, Shot(args.start_frame, args.end_frame), fit.track),
            }
            print(json.dumps(report, indent=2, allow_nan=False))
            return
        if args.command in ("track", "track-wasb"):
            if args.model_source is not None:
                report = run_tracknet(video, args.model_source, args.weights, args.device, args.threads)
            else:
                upstream_path = args.upstream or Path("data/wasb/WASB-SBDT")
                weights = args.weights or Path("data/wasb/wasb_tennis_best.pth.tar")
                sinks = {}
                if args.save_candidates:
                    blobs = [[] for _ in video.timestamps_s]
                    weak = [[] for _ in video.timestamps_s]

                    def collect(index, candidates):
                        blobs[index] = [[float(x) for x in (*c["xy"], c["score"])] for c in candidates]

                    sinks = dict(candidate_sink=collect, peak_sink=lambda i, peaks: weak[i].extend(peaks))
                report = run_wasb(video, upstream_path, weights, args.device, args.threads,
                                  recovery_threshold=args.recover_weak, **sinks)
                if args.save_candidates:
                    cache = {k: v for k, v in report.items() if k != "ball_track"}
                    with args.save_candidates.open("x") as stream:
                        json.dump(dict(cache, blobs=blobs, weak=weak), stream, allow_nan=False)
            print(json.dumps(report, indent=2, allow_nan=False))
            return
        if args.command == "interpolate-track":
            report = json.loads(args.ball_track.read_text(encoding="utf-8"))
            result = interpolate_short_gaps(video, report, args.max_gap_s)
            print(json.dumps(result, indent=2, allow_nan=False))
            return
        if args.command == "evaluate-track":
            report = json.loads(args.ball_track.read_text(encoding="utf-8"))
            review = json.loads(args.review.read_text(encoding="utf-8"))
            print(json.dumps(evaluate_review(video, report, review), indent=2, allow_nan=False))
            return
        if args.command == "import-tennis-vision":
            print(json.dumps(import_ball_track(video, args.artifact), indent=2, allow_nan=False))
            return
        if args.command == "render-analysis":
            from .analysis_overlay import render_analysis
            render_analysis(video, json.loads(args.input.read_text()), json.loads(args.prediction.read_text()),
                            args.output, args.html, debug_detections=args.debug_detections)
            return
        if args.command == "render":
            report = json.loads(args.ball_track.read_text(encoding="utf-8"))
            render_overlay(video, read_ball_track(video, report), args.output)
            return
        output = {
            "video": str(args.video),
            "width": video.width,
            "height": video.height,
            "frame_count": len(video.timestamps_s),
        }
        if args.command == "probe":
            output["timestamps_s"] = video.timestamps_s
        else:
            observations = json.loads(args.observations.read_text(encoding="utf-8"))
            if args.ball_track is None:
                points = tuple(BallPoint(**point) for point in observations.get("ball_track", []))
            else:
                report = json.loads(args.ball_track.read_text(encoding="utf-8"))
                points = read_ball_track(video, report)
            shots = tuple(read_shot(shot) for shot in observations["shots"])
            output["source"] = observations.get("source")
            output["shots"] = analyze(video, points, shots, player_frames=player_frames)
        print(json.dumps(output, indent=2, allow_nan=False))
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"{error.cmd[0]} could not process {args.video}: {error.stderr.strip()}\n")
    except (OSError, AttributeError, ValueError, TypeError, KeyError, RuntimeError) as error:
        parser.exit(1, f"snufspin: {error}\n")


if __name__ == "__main__":
    main()
