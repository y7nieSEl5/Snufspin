"""Optional player motion veto. Pose can only protect additional footage."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from score import read_rows


def motion_times(report):
    # No pose template, contact decision, or negative evidence from an unseen player.
    times = report["timestamps_s"]
    cues = []
    for i in range(1, len(times)):
        dt = times[i] - times[i - 1]
        if not 0.06 <= dt <= 0.15:
            continue
        for side in ("near", "far"):
            prev, cur = (report["frames"][j][side] for j in (i - 1, i))
            for a, b in zip(prev, cur, strict=True):
                if not (a["visible"] and b["visible"]) or a["track_id"] != b["track_id"]:
                    continue
                h = np.mean([p["box_xyxy_px"][3] - p["box_xyxy_px"][1] for p in (a, b)])
                x, y = (np.array(p["keypoints"]) for p in (a, b))
                valid = np.minimum(x[:, 2], y[:, 2]) >= 0.5
                torso = [k for k in (5, 6, 11, 12) if valid[k]]
                if len(torso) < 2 or h < 25:
                    continue
                v = (y[:, :2] - x[:, :2]) / (dt * h)
                body = np.median(v[torso], axis=0)
                fast_arm = any(valid[k] and np.linalg.norm(v[k] - body) > 2.5 for k in (9, 10))
                if fast_arm or np.linalg.norm(body) > 1.8:
                    cues.append(times[i])
    return sorted(set(cues))


def extract(
    folder, weights, dest, *, keys=None, include_players=False, zoom=False, hz=10, image_size=1280
):
    import cv2
    from snufspin.calibration import Calibration, Camera, CourtMapping, Intrinsics
    from snufspin.players import player_report
    from snufspin.pose import (
        PoseDetector,
        _predict_batches,
        distant_crop,
        merge_views,
        with_shirt,
    )
    from snufspin.video import Video

    from fresh_batch import PLAN, ROOT, SOURCES
    from lens import Lens

    detector = PoseDetector(weights, "cuda", image_size, 16)
    cv2.setNumThreads(2)
    with dest.open("x") as out:
        for row in read_rows(folder / "reference/tracks.jsonl"):
            key = row["id"]
            if keys is not None and key not in keys:
                continue
            cal = json.loads((ROOT / SOURCES[PLAN[key][0]]["calibration"]).read_text())
            c = row["camera"]
            lens = Lens.from_calibration(cal, c["image_size_px"])
            rot = np.array(c["world_to_camera"])
            camera = Camera(Intrinsics(lens.k), rot, -rot @ c["position_m"])
            mapping = Calibration(CourtMapping.from_camera(camera), {}, camera)
            t = np.array(row["frame_times_s"])
            indices = np.unique(np.searchsorted(t, np.arange(0, t[-1], 1 / hz)))
            path = folder / key / "clip.mp4"
            video = Video(path, *map(int, lens.size), tuple(t[indices].tolist()))

            crop = distant_crop(video, camera) if zoom else None

            def poses(path=path, indices=indices, lens=lens, crop=crop, video=video):
                cap = cv2.VideoCapture(str(path))
                batch = []
                try:
                    next_frame = 0
                    for i in indices:
                        while next_frame < i:
                            if not cap.grab():
                                raise ValueError("Short video")
                            next_frame += 1
                        ok, image = cap.read()
                        next_frame += 1
                        if not ok:
                            raise ValueError("Missing pose frame")
                        batch.append(lens.image(image))
                        if len(batch) == 16 or i == indices[-1]:

                            def predict(frames):
                                return detector.model.predict(frames, **detector.options)

                            whole = list(_predict_batches(batch, predict, 16))
                            if crop is not None:
                                x, y, right, bottom = crop
                                tiles = [im[y:bottom, x:right] for im in batch]
                                extra = _predict_batches(tiles, predict, 16)
                                whole = [
                                    merge_views(original, detail, crop, video)
                                    for original, detail in zip(whole, extra, strict=True)
                                ]
                            for im, people in zip(batch, whole, strict=True):
                                yield [with_shirt(im, p) for p in people]
                            batch = []
                finally:
                    cap.release()

            digest = hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()
            report = player_report(video, mapping, digest, "auto", poses(), detector.source)
            if report["video_sha256"] != row["video_sha256"]:
                raise ValueError("Unmatched player source")
            # Keep the existing motion veto on its original 10 Hz grid.
            veto_report = report
            if hz != 10:
                # Sparse or variable-rate video can deduplicate requested frames.
                desired = np.unique(np.searchsorted(t, np.arange(0, t[-1], 0.1)))
                positions = np.unique(np.searchsorted(indices, desired).clip(max=len(indices) - 1))
                veto_report = {
                    k: [report[k][i] for i in positions] for k in ("timestamps_s", "frames")
                }
            info = {
                "id": key,
                "video_sha256": row["video_sha256"],
                "motion_s": motion_times(veto_report),
            }
            if zoom:
                info["distant_crop"] = crop
            if include_players:
                info.update(timestamps_s=report["timestamps_s"], frames=report["frames"])
            print(json.dumps(info), file=out, flush=True)
            print(key, len(indices), len(info["motion_s"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "weights", "dest"):
        p.add_argument(arg, type=Path)
    p.add_argument("--keys", nargs="+")
    p.add_argument("--include-players", action="store_true")
    p.add_argument("--zoom", action="store_true")
    p.add_argument("--hz", type=int, choices=[10, 20, 30], default=10)
    p.add_argument("--image-size", type=int, choices=[1280, 1536, 1920], default=1280)
    extract(**vars(p.parse_args()))
