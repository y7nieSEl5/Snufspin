"""Translate cached Snufspin WASB and camera sidecars into the Rust shot input."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.trajectory.ad_representations import write_json
from snufspin.bounce_detection import detect, incoming_prefix, predict_landing
from snufspin.calibration import Camera, Intrinsics
from snufspin.tracking import BallPoint
from snufspin.video import Video


def export(track, calibration, start, end, context_start=None, preceding_bounce=None, toss=None,
           *, bounce_frame=None, bounce_sigma_ms=None, auto_bounce=False,
           rebound_window_ms=150, rebound_stop_frame=None):
    if calibration["video_sha256"] != track["video_sha256"]:
        raise ValueError("camera and track must refer to the same video")
    if any(track[key] != calibration[key] for key in ("width", "height", "frame_count")):
        raise ValueError("camera and track frame metadata differ")
    times = track["timestamps_s"]
    if rebound_window_ms not in (150, 300, 450, 600):
        raise ValueError("rebound window must be 150, 300, 450 or 600 ms")
    if rebound_window_ms > 150 and (bounce_frame is None or rebound_stop_frame is None):
        raise ValueError("long rebound export needs a reviewed bounce and an exclusive next-event/track-end frame")
    if rebound_stop_frame is not None and (bounce_frame is None or not bounce_frame < rebound_stop_frame <= len(times)):
        raise ValueError("rebound stop frame must follow the bounce and be within the track")
    if not 0 <= start < end < len(times) or (context_start is not None and not 0 <= context_start < start):
        raise ValueError("invalid shot or pre-contact frame range")
    if auto_bounce and bounce_frame is not None:
        raise ValueError("choose automatic or reviewed bounce timing")
    if bounce_frame is not None and not end <= bounce_frame < len(times):
        raise ValueError("the bounce frame must be at or after the last incoming frame")
    if bounce_sigma_ms is not None and (bounce_frame is None or not np.isfinite(bounce_sigma_ms)
                                        or bounce_sigma_ms < 0):
        raise ValueError("a finite nonnegative bounce uncertainty requires a bounce frame")
    encoded = calibration["camera"]
    intrinsics = Intrinsics(encoded["K"], encoded["distortion"])
    camera = Camera(intrinsics, encoded["R"], encoded["t"])
    by_frame = {sample["frame"]: sample for sample in track["ball_track"] if sample["provenance"] == "measured"}
    size = np.array([track["width"], track["height"]])
    origin = times[start]

    def detections(first, last):
        result = []
        for frame in range(first, last + 1):
            if frame in by_frame:
                point = by_frame[frame]
                xy = intrinsics.undistort([[point["x_px"], point["y_px"]]])[0]
                if np.all((0 <= xy) & (xy < size)):
                    result.append({"time_s": times[frame] - origin, "pixel": xy.tolist()})
        return result

    context = None
    if context_start is not None or preceding_bounce is not None or toss is not None:
        context = {
            "detections": [] if context_start is None else detections(context_start, start - 1),
            "preceding_bounce": preceding_bounce,
            "toss": toss,
        }
    automatic_fields = {}
    if auto_bounce:
        measured, outgoing, event, end, detection_report = automatic_split(
            track, camera, by_frame, start, end)
        automatic_fields["bounce_detection"] = detection_report
        if event is not None:
            automatic_fields.update(bounce=event, outgoing_detections=outgoing)
        duration = event["time_s"] if event else times[end] - origin
    else:
        measured = detections(start + 1, end - 1)
        duration = times[end] - origin
    result = {
        "duration_s": duration,
        "camera": {
            "position_m": camera.center.tolist(),
            "world_to_camera": camera.R.tolist(),
            "focal_px": np.diag(intrinsics.K)[:2].tolist(),
            "principal_px": intrinsics.K[:2, 2].tolist(),
            "image_size_px": size.tolist(),
        },
        "detections": measured,
        "pre_contact": context,
        "score_frames": [{"frame": frame, "time_s": times[frame] - origin} for frame in range(start, end + 1)],
    }
    if bounce_frame is not None:
        mark = times[bounce_frame]
        last = min(bounce_frame+1, len(times)-1)
        cadence = (times[last]-times[bounce_frame-1])/(last-bounce_frame+1)
        sigma = cadence*np.sqrt(7/12) if bounce_sigma_ms is None else bounce_sigma_ms/1000
        half_interval = 1.5*cadence if bounce_sigma_ms is None else 2*sigma
        rebound_end = int(np.searchsorted(times, mark+rebound_window_ms/1000, side="right"))-1
        if rebound_stop_frame is not None:
            rebound_end = min(rebound_end, rebound_stop_frame-1)
        result.update(bounce={"time_s": mark-origin, "sigma_s": float(sigma),
                              "half_interval_s": half_interval},
                      outgoing_detections=detections(bounce_frame+1, rebound_end))
    result.update(automatic_fields)
    return result


def automatic_split(track, camera, by_frame, start, search_end):
    clock = np.array(track["timestamps_s"])
    origin = clock[start]
    width, height = track["width"], track["height"]
    frames = np.array(sorted(i for i in by_frame if start < i <= search_end), dtype=int)
    raw = np.array([[by_frame[i]["x_px"], by_frame[i]["y_px"]] for i in frames]).reshape(-1, 2)
    pixels = camera.intrinsics.undistort(raw) if len(raw) else raw
    valid = np.all((pixels >= 0) & (pixels < [width, height]), axis=1)
    frames, pixels = frames[valid], pixels[valid]
    times = clock[frames] - origin
    cadence = float(np.median(np.diff(clock[start:search_end+1])))
    proposal = detect(frames, times, pixels, camera, width, cadence)

    def observations(mask):
        return [{"time_s": float(t), "pixel": xy.tolist()} for t, xy in zip(times[mask], pixels[mask])]

    if proposal is not None:
        t = proposal.time_s
        # Use the shot-relative clock throughout, including for the bracketing frame.
        offset = np.searchsorted(clock[start:search_end+1] - origin, t, side="right") - 1
        end = int(start + offset)
        nearest = int(start + np.argmin(abs(clock[start:search_end+1] - origin - t)))
        mark = {"time_s": t, "sigma_s": proposal.sigma_s, "half_interval_s": 2 * proposal.sigma_s}
        report = {"status": "observed", "frame": nearest, "time_s": t, "score": proposal.score}
        return observations(times < t), observations((times > t) & (times <= t + .150)), mark, end, report

    count = incoming_prefix(frames, times, pixels, width) if len(times) and times[0] <= .15 else 0
    points = tuple(BallPoint(int(i), by_frame[i]["x_px"], by_frame[i]["y_px"], "measured")
                   for i in frames[:count])
    video = Video(Path("cached_wasb_track"), width, height, clock)
    landing = predict_landing(video, camera, points, start)
    report = {"status": "unconfirmed", "reason": "no_supported_rebound",
              "incoming_points": count, "predicted_landing": landing}
    end = int(frames[count-1]) if count else start + 1
    return observations(slice(0, count)), [], None, end, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("first_frame", type=int)
    parser.add_argument("last_frame", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--context-start", type=int)
    parser.add_argument("--preceding-bounce", action=argparse.BooleanOptionalAction)
    parser.add_argument("--toss", action=argparse.BooleanOptionalAction)
    bounce = parser.add_mutually_exclusive_group()
    bounce.add_argument("--auto-bounce", action="store_true", help="Search through last_frame for the first court bounce after first_frame (racket hit)")
    bounce.add_argument("--bounce-frame", type=int, help="Reviewed first court contact frame")
    parser.add_argument("--bounce-sigma-ms", type=float, help="Contact-time standard deviation in milliseconds")
    parser.add_argument("--rebound-window-ms", type=int, choices=(150, 300, 450, 600), default=150)
    parser.add_argument("--rebound-stop-frame", type=int,
                        help="Exclusive next hit/bounce or track-end frame; required for windows above 150 ms")
    args = parser.parse_args()
    write_json(args.output, export(json.loads(args.track.read_bytes()), json.loads(args.calibration.read_bytes()),
                                   args.first_frame, args.last_frame, args.context_start, args.preceding_bounce, args.toss,
                                   bounce_frame=args.bounce_frame, bounce_sigma_ms=args.bounce_sigma_ms, auto_bounce=args.auto_bounce,
                                   rebound_window_ms=args.rebound_window_ms, rebound_stop_frame=args.rebound_stop_frame))
