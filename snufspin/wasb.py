"""Adapt the official WASB Tennis detector to Snufspin's video and track format."""

from collections import defaultdict, deque
from contextlib import closing
from pathlib import Path
import subprocess
import sys

from .tracking import BallPoint, file_sha256, track_report
from .video import Video, decode_bgr_frames


REVISION = "923462cacdeb3353b84ddebdedb3f4b7a8553b0f"
WEIGHTS_SHA256 = "9d391239ab10c733f8e5bfadf16ab72838e7a8ebc88e8ae2038501c03d42b4bb"


def _selected_frames(frames, window_size, detect, tracker, candidate_sink=None, spacing=1):
    """Select each frame after all stride-1 windows that include it have run."""
    def select(frame):
        candidates = pending.pop(frame, [])
        if candidate_sink is not None:
            candidate_sink(frame, candidates)
        return tracker.update(candidates)

    if type(spacing) is not int or spacing < 1:
        raise ValueError("Frame spacing must be a positive integer")
    # Advance one source frame per window, even when inputs span multiple ticks.
    span = (window_size - 1) * spacing + 1
    window = deque(maxlen=span)
    pending = defaultdict(list)
    next_frame = 0
    frame_count = 0
    for frame in frames:
        window.append(frame)
        frame_count += 1
        if len(window) < span:
            continue
        # The upstream Tennis loader assigns the oldest output to the first
        # frame of the window when frames_in == frames_out.
        for offset, candidates in enumerate(detect(list(window)[::spacing])):
            pending[next_frame + offset * spacing].extend(candidates)
        yield next_frame, select(next_frame)
        next_frame += 1
    for frame_index in range(next_frame, frame_count):
        yield frame_index, select(frame_index)


def run_wasb(video: Video, upstream: Path, weights: Path, device: str = "cpu", threads: int = 4,
             *, candidate_sink=None, heatmap_sink=None, spacing=1) -> dict:
    if threads < 1:
        raise ValueError("--threads must be positive")
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except subprocess.CalledProcessError as error:
        raise ValueError("--upstream must point to the WASB-SBDT git checkout") from error
    if revision != REVISION or not (upstream / "src" / "configs").is_dir():
        raise ValueError(f"expected a WASB-SBDT checkout at {REVISION}")
    if subprocess.check_output(["git", "-C", str(upstream), "status", "--porcelain", "--", "src"]):
        raise ValueError("the pinned WASB-SBDT src directory must be clean")
    if not weights.is_file() or file_sha256(weights) != WEIGHTS_SHA256:
        raise ValueError("--weights must be the official WASB (Ours) Tennis checkpoint; see README.md")

    # WASB uses top-level imports rooted at its src directory.
    sys.path.insert(0, str((upstream / "src").resolve()))
    try:
        import cv2
        import numpy as np
        import torch
        from omegaconf import OmegaConf
        from PIL import Image
        from dataloaders import build_img_transforms, get_transform
        from detectors.postprocessor import TracknetV2Postprocessor
        from models import build_model
        from trackers import build_tracker
    except ImportError as error:
        raise ValueError("install WASB's dependencies with pip install -r requirements-wasb.txt") from error
    finally:
        sys.path.pop(0)

    config_dir = upstream / "src" / "configs"
    cfg = {
        "model": OmegaConf.load(config_dir / "model" / "wasb.yaml"),
        "detector": OmegaConf.load(config_dir / "detector" / "tracknetv2.yaml"),
        "dataloader": OmegaConf.load(config_dir / "dataloader" / "default.yaml"),
        "tracker": OmegaConf.load(config_dir / "tracker" / "online.yaml"),
    }
    post_cfg = cfg["detector"]["postprocessor"]
    input_wh = (cfg["model"]["inp_width"], cfg["model"]["inp_height"])
    output_wh = (cfg["model"]["out_width"], cfg["model"]["out_height"])
    window_size = cfg["model"]["frames_in"]
    _, transform = build_img_transforms(cfg)

    torch.set_num_threads(threads)
    model = build_model(cfg)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    postprocessor = TracknetV2Postprocessor(cfg)
    tracker = build_tracker(cfg)

    # The affine transforms depend only on the source frame dimensions.
    frame_shape = (video.height, video.width, 3)
    geometry = np.empty(frame_shape, dtype=np.uint8)
    forward = get_transform(geometry, input_wh)
    inverse = {0: torch.from_numpy(get_transform(geometry, output_wh, inv=1)).unsqueeze(0)}

    def prepare(pixels):
        bgr = np.frombuffer(pixels, dtype=np.uint8).reshape(frame_shape)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        warped = cv2.warpAffine(rgb, forward, input_wh, flags=cv2.INTER_LINEAR)
        return transform(Image.fromarray(warped))

    window_start = 0

    def detect(window):
        nonlocal window_start
        tensor = torch.cat(tuple(window), dim=0).unsqueeze(0).to(device)
        outputs = postprocessor.run(model(tensor), inverse)[0]
        for offset in range(cfg["model"]["frames_out"]):
            heatmap = outputs[offset][0]
            if heatmap_sink is not None:
                heatmap_sink(window_start + offset * spacing, heatmap["hm"], heatmap["trans"])
            yield [
                {"xy": xy, "score": score, "scale": 0}
                for xy, score in zip(heatmap["xys"], heatmap["scores"])
            ]

        window_start += 1

    points = []
    # The upstream tracker spells infinity np.Inf, removed in NumPy 2.
    needs_inf_alias = not hasattr(np, "Inf")
    if needs_inf_alias:
        np.Inf = np.inf
    try:
        with torch.inference_mode(), closing(decode_bgr_frames(video)) as frames:
            for frame_index, result in _selected_frames(map(prepare, frames), window_size, detect, tracker, candidate_sink, spacing):
                x, y = float(result["x"]), float(result["y"])
                if result["visi"] and 0 <= x < video.width and 0 <= y < video.height:
                    points.append(BallPoint(frame_index, x, y, "measured"))
    finally:
        if needs_inf_alias:
            del np.Inf

    return track_report(video, tuple(points), {
        "engine": "wasb-tennis",
        "upstream_revision": revision,
        "weights_sha256": WEIGHTS_SHA256,
        "input_width": input_wh[0],
        "input_height": input_wh[1],
        "stride": 1,
        **({"frame_spacing": spacing} if spacing != 1 else {}),
        "frames_in": window_size,
        "frames_out": cfg["model"]["frames_out"],
        "batch_size": 1,
        "device": device,
        "threads": threads,
        "heatmap_threshold": post_cfg["score_threshold"],
        "heatmap_scale": post_cfg["scales"][0],
        "blob_detection": post_cfg["blob_det_method"],
        "use_heatmap_weight": post_cfg["use_hm_weight"],
        "tracker": cfg["tracker"]["name"],
        "max_displacement_px": cfg["tracker"]["max_disp"],
    })
