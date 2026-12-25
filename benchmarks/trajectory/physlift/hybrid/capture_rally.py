"""Prepare the hand_toss anchor, 30 Hz player stream and independent far view."""

import argparse
import json
from argparse import Namespace
from pathlib import Path

import cv2
import torch

import activity_pose
import far_wasb
import fresh_batch
import impact_apply
from lens import Lens
from track_paths import associate
from snufspin.calibration import read_calibration
from snufspin.video import probe_video
from snufspin.wasb import run_wasb


def dump(path, data):
    with path.open("x") as out:
        json.dump(data, out, allow_nan=False)


def camera_for_capture(video, report):
    camera = read_calibration(video, report).camera
    if camera is None or camera.intrinsics.distortion is not None and camera.intrinsics.distortion.any():
        raise ValueError("Rally replay requires a pinhole calibration without distortion")
    return dict(image_shape=dict(width=video.width, height=video.height),
                camera_model="pinhole", dist_coeffs=[], K=camera.intrinsics.K.tolist(),
                R_w2c=camera.R.tolist(), t_c2w=camera.center.tolist())


def save_track(row, key, cal, digest, times, size, blobs, selected):
    """Associate detections without re-fitting the accepted pinhole camera."""
    lens = Lens.from_calibration(cal, size)
    camera = dict(position_m=cal["t_c2w"], world_to_camera=cal["R_w2c"], **lens.intrinsics())
    path = associate(times, blobs, selected, size)
    if lens.d.size:
        path = lens.path(path)
    samples = [dict(time_s=times[i], pixel=path[i]) for i in sorted(path)]
    dump(row, dict(id=key, camera=camera, frame_times_s=times, video_sha256=digest, samples=samples))


def capture(folder, upstream, weights, impact):
    key = folder.name
    source = folder / "clip.mp4"
    video = probe_video(source)
    if (video.width, video.height) != (1920, 1088):
        raise ValueError("Expected normalized 1920x1088 input")
    cal_path = folder / "cal.json"
    if not cal_path.exists():
        report = json.loads((folder / "camera.json").read_text())
        dump(cal_path, camera_for_capture(video, report))
    cal = json.loads(cal_path.read_text())
    if cal["camera_model"] != "pinhole" or any(cal["dist_coeffs"]):
        raise ValueError("Undistort footage before rally analysis")
    blobs = []
    weak = [[] for _ in video.timestamps_s]

    def collect(i, points):
        if i != len(blobs):
            raise ValueError("Out of order WASB frame")
        blobs.append([[float(x) for x in (*p["xy"], p["score"])] for p in points])

    track = run_wasb(video, upstream / "wasb",
                     upstream / "fpfilter/pretrained_weights/wasb_tennis_best.pth.tar",
                     "cuda", candidate_sink=collect, peak_sink=lambda i, pts: weak[i].extend(pts))
    digest = track["video_sha256"]
    selected = {p["frame"]: [p["x_px"], p["y_px"]] for p in track["ball_track"]
                if p["provenance"] == "measured"}
    if len(blobs) != len(weak):
        raise ValueError("Incomplete WASB capture")
    dump(folder / "candidates.json", dict(video_sha256=digest, selected=selected, blobs=blobs))
    dump(folder / "peaks.json", dict(video_sha256=digest, weak=weak))
    row = folder / "input.jsonl"
    save_track(row, key, cal, digest, track["timestamps_s"], [video.width, video.height], blobs, selected)
    impact_apply.track(Namespace(track=row, video=source, candidates=folder / "candidates.json",
                                 peaks=folder / "peaks.json", calibration=cal_path, device="cuda",
                                 motion=folder / "motion.npz", ranker=impact / "rank",
                                 native=impact / "native", ranked=None, trajectory=None,
                                 output=folder / "contact.jsonl"))
    fresh_batch.PLAN[key] = (len(fresh_batch.SOURCES), 0, 0)
    fresh_batch.SOURCES.append({"calibration": str(cal_path)})
    pose = folder / "pose"
    (pose / "reference").mkdir(parents=True)
    (pose / "reference/tracks.jsonl").symlink_to(row)
    (pose / key).mkdir()
    (pose / key / "clip.mp4").symlink_to(source)
    dest = folder / f"{key}-30.jsonl"
    activity_pose.extract(pose, weights, dest, keys=[key], include_players=True, zoom=True,
                          hz=30, image_size=1536)
    report = json.loads(dest.read_text())
    if report["distant_crop"] is None:
        dump(folder / "zoom.json", dict(video_sha256=digest, crop=None,
                                         blobs=[[] for _ in video.timestamps_s]))
    else:
        far_wasb.capture(source, report, upstream, folder / "zoom.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "upstream", "weights", "impact"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    capture(args.folder.resolve(), args.upstream, args.weights, args.impact)
