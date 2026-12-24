"""Recover tracked pose on the four auxiliary training videos on the compute host."""

import json
import sys
from pathlib import Path

import numpy as np

from data import ROOT, TAG, rows


def capture(key):
    players = ROOT / "snufspin-players.DrYe14"
    sys.path.insert(0, str(players))
    from snufspin.calibration import Calibration, Camera, CourtMapping, Intrinsics
    from snufspin.players import player_report
    from snufspin.pose import PoseDetector
    from snufspin.video import probe_video

    split = "train" if key.startswith("train") else "test"
    row = next(r for r in rows(TAG / f"abcd/reviewed-final/{split}.jsonl") if r["id"] == key)
    video = probe_video(TAG / "abcd" / key / "clip.mp4")
    cam = row["camera"]
    f, g = cam["focal_px"]
    u, v = cam["principal_px"]
    rot = np.asarray(cam["world_to_camera"])
    camera = Camera(Intrinsics([[f, 0, u], [0, g, v], [0, 0, 1]]), rot, -rot @ cam["position_m"])
    calibration = Calibration(CourtMapping.from_camera(camera), {}, camera)
    detector = PoseDetector(players / "yolo11m-pose.pt", "cuda", 1280, 12)
    pose = player_report(
        video,
        calibration,
        None,
        "singles",
        detector.frames(video, camera),
        detector.source,
    )
    assert pose["video_sha256"] == row["video_sha256"]
    Path(key + ".pose").write_text(json.dumps(pose))


if __name__ == "__main__":
    capture(sys.argv[1])
