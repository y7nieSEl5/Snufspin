"""Feed calibrated COCO player observations into the released RallyClip temporal head."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
import sys

import numpy as np


def sample_indices(times, fps):
    """RallyClip takes the first frame at or after each target timestamp."""
    target = 0.
    for i, t in enumerate(times):
        if t >= target:
            yield i
            target += 1 / fps


def choose(players, foreground, preferred=None):
    visible = [p for p in players if p["visible"]]
    if not visible:
        return None
    if preferred is not None and players[preferred]["visible"]:
        return players[preferred]
    # Mirror the released slot ranking on already court-filtered candidates.
    if foreground:
        return max(visible, key=lambda p: p["box_xyxy_px"][3])
    center = min(abs(p["y_m"] - 10.97 / 2) for p in visible)
    central = [p for p in visible if abs(p["y_m"] - 10.97 / 2) <= center + 1.]
    return min(central, key=lambda p: abs(p["x_m"] - 23.77 / 2))


def convert(player, scale):
    if player is None:
        return None
    joints = np.asarray(player["keypoints"], dtype=np.float32)
    box = np.asarray(player["box_xyxy_px"], dtype=np.float32)
    if joints.shape != (17, 3) or box.shape != (4,):
        raise ValueError("Expected 17 COCO joints and an xyxy box")
    return dict(keypoints=joints[:, :2] * scale, conf=joints[:, 2],
                box=box * np.tile(scale, 2), box_conf=player["confidence"])


def slot_rows(data, indices, feature, preference=(None, None)):
    front = data["camera_end"]
    if front not in ("near", "far"):
        raise ValueError("RallyClip needs the calibrated camera end")
    back = "far" if front == "near" else "near"
    scale = np.array([feature["screen_width"] / data["width"],
                      feature["screen_height"] / data["height"]], dtype=np.float32)
    for i in indices:
        frame = data["frames"][i]
        near = choose(frame[front], True, preference[0])
        far = choose(frame[back], False, preference[1])
        yield 0, dict(near=convert(near, scale), far=convert(far, scale))


def run_head(artifact, manifest, data, indices, preference=(None, None)):
    from infer import (HeatmapDecodeConfig, decode_heatmap_segments, load_scaler_asset,
                       run_multitrack_windowed_inference_onnx_stream)
    from rallyclip_engine.models import _iter_v2_features

    feature = manifest["feature_pipeline"]
    fps = feature["sample_fps"]
    slots = slot_rows(data, indices, feature, preference)
    rows = _iter_v2_features(slots, feature["feature_set"], feature,
                             feature["screen_width"], feature["screen_height"], fps)
    features = np.stack([row for row, _ in rows])
    if features.shape != (len(indices), 290) or not np.isfinite(features).all():
        raise ValueError("Invalid near/far feature rows")
    present = features[:, [0, 145]] == 1
    scaler = load_scaler_asset(str(artifact / "scaler.json"))
    scaled = (scaler.transform(row[None, :])[0].astype(np.float32) for row in features)
    inference = manifest["inference"]
    tracks = run_multitrack_windowed_inference_onnx_stream(
        str(artifact / "model.onnx"), scaled, inference["seq_len_frames"], inference["overlap_frames"])
    if tracks.shape != (3, len(indices)) or not np.isfinite(tracks).all():
        raise ValueError("Invalid temporal predictions")
    params = manifest["postprocess"]["params"]
    fields = HeatmapDecodeConfig.__dataclass_fields__
    config = HeatmapDecodeConfig(**{k: v for k, v in params.items() if k in fields})
    times = np.arange(len(indices), dtype=np.float64) / fps
    live = decode_heatmap_segments(*tracks.astype(np.float64), times, config)
    return dict(live_s=live, samples=len(indices), near=int(present[:, 0].sum()),
                far=int(present[:, 1].sum()), both=int(present.all(axis=1).sum()),
                activity=tracks[0].tolist())


def run_file(path, artifact, manifest, check_pairs):
    raw = path.read_bytes()
    data = json.loads(raw)
    times = data["timestamps_s"]
    if (data["schema_version"] != 1 or data["court_model"] != "tennis-metric-v1"
            or len(times) != data["frame_count"] or len(times) != len(data["frames"])
            or times[0] != 0 or not np.isfinite(times).all() or not (np.diff(times) > 0).all()
            or any(i != frame["frame"] for i, frame in enumerate(data["frames"]))):
        raise ValueError(f"Invalid player observations in {path}")
    fps = manifest["feature_pipeline"]["sample_fps"]
    indices = list(sample_indices(times, fps))
    result = run_head(artifact, manifest, data, indices)
    result.update(video_sha256=data["video_sha256"], players_sha256=hashlib.sha256(raw).hexdigest(),
                  timestamps_sha256=hashlib.sha256(json.dumps(times).encode()).hexdigest(),
                  camera_end=data["camera_end"], mode=data["mode"], frame_indices=indices, fps=fps)
    if check_pairs and data["mode"] == "doubles":
        # Prefer the same tracked partner whenever visible. Retain the other
        # partner during absences so missingness stays fixed across runs.
        result["preferred_pairs"] = {}
        front = data["camera_end"]
        back = "far" if front == "near" else "near"

        def observed(side):
            return [slot for slot in (0, 1)
                    if any(data["frames"][i][side][slot]["visible"] for i in indices)]

        for near, far in product(observed(front), observed(back)):
            pair = run_head(artifact, manifest, data, indices, (near, far))
            result["preferred_pairs"][f"{near + 1}/{far + 1}"] = pair["live_s"]
    return result


def main(repo, players, check_pairs):
    sys.path.insert(0, str((repo / "src").resolve()))
    from runtime.artifact import verify_artifact_dir

    artifact = repo / "models/rallyclip_v0.8.0"
    verify_artifact_dir(artifact)
    manifest = json.loads((artifact / "manifest.json").read_text())
    results = {}
    for key in ("mar4", "oct2", "mar9"):
        folder = players / key
        results[key] = run_file(folder / "players.json", artifact, manifest, check_pairs)
        extra = folder / "players-two-slots.json"
        if check_pairs and extra.exists():
            alternative = run_file(extra, artifact, manifest, True)
            if (alternative["video_sha256"] != results[key]["video_sha256"]
                    or alternative["timestamps_sha256"] != results[key]["timestamps_sha256"]):
                raise ValueError(f"Two-slot video mismatch for {key}")
            results[key]["two_slots"] = alternative
    print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Pinned RallyClip checkout")
    parser.add_argument("players", type=Path, help="Parent of the three per-clip players.json files")
    parser.add_argument("--check-pairs", action="store_true", help="Also check doubles slot preferences")
    main(**vars(parser.parse_args()))
