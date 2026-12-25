"""Adapt the official WASB Tennis detector to Snufspin's video and track format."""

from collections import defaultdict, deque
from contextlib import closing
from itertools import islice
from pathlib import Path
import hashlib
import sys

from .tracking import BallPoint, file_sha256, track_report
from .video import Video, decode_bgr_frames


REVISION = "923462cacdeb3353b84ddebdedb3f4b7a8553b0f"
WEIGHTS_SHA256 = "9d391239ab10c733f8e5bfadf16ab72838e7a8ebc88e8ae2038501c03d42b4bb"


def _selected_frames(frames, window_size, detect, tracker, candidate_sink=None):
    """Select each frame after all stride-1 windows that include it have run."""
    window = deque(maxlen=window_size)
    pending = defaultdict(list)

    def select(index):
        candidates = pending.pop(index, [])
        if candidate_sink is not None:
            candidate_sink(index, candidates)
        return tracker.update(candidates)

    next_frame = 0
    frame_count = 0
    for frame in frames:
        window.append(frame)
        frame_count += 1
        if len(window) < window_size:
            continue
        # The upstream Tennis loader assigns the oldest output to the first
        # frame of the window when frames_in == frames_out.
        for offset, candidates in enumerate(detect(window)):
            pending[next_frame + offset].extend(candidates)
        yield next_frame, select(next_frame)
        next_frame += 1
    for frame_index in range(next_frame, frame_count):
        yield frame_index, select(frame_index)


# Digest of the complete src tree exported from REVISION.
SOURCE_SHA256 = "e53ebef9cc396a723446c7738a685fd5c24e29d21131e2ae368af7e54c7b8784"


def source_digest(src):
    digest = hashlib.sha256()
    for path in sorted(src.rglob("*")):
        if "__pycache__" in path.parts or path.name == ".DS_Store" or path.suffix == ".pyc":
            continue
        if path.is_file():
            digest.update(path.relative_to(src).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def validate_assets(upstream, weights):
    if source_digest(upstream / "src") != SOURCE_SHA256:
        raise ValueError(f"expected unmodified WASB-SBDT src from {REVISION}")
    if not weights.is_file() or file_sha256(weights) != WEIGHTS_SHA256:
        raise ValueError("--weights must be the official WASB (Ours) Tennis checkpoint; see README.md")


def _detector(video, upstream, weights, device, threads):
    if threads < 1:
        raise ValueError("--threads must be positive")
    validate_assets(upstream, weights)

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
    input_wh = (cfg["model"]["inp_width"], cfg["model"]["inp_height"])
    output_wh = (cfg["model"]["out_width"], cfg["model"]["out_height"])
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
    inverse = torch.from_numpy(get_transform(geometry, output_wh, inv=1))

    def prepare(pixels):
        bgr = np.frombuffer(pixels, dtype=np.uint8).reshape(frame_shape)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        warped = cv2.warpAffine(rgb, forward, input_wh, flags=cv2.INTER_LINEAR)
        return transform(Image.fromarray(warped))

    def predict(windows):
        batch = torch.stack([torch.cat(tuple(w), dim=0) for w in windows]).to(device)
        matrices = {0: inverse.expand(len(windows), -1, -1)}
        return postprocessor.run(model(batch), matrices)

    return cfg, tracker, prepare, predict


def _spaced_windows(frames, size, requests):
    """Share each triplet across requested frames and keep only a rolling input buffer."""
    jobs = defaultdict(set)
    for i, step in requests:
        if type(step) is not int or type(i) is not int or step < 2 or not 0 <= i < size:
            raise ValueError("invalid frame or spacing")
        for offset in range(3):
            start = i - step*offset
            stop = start + 2*step
            if start >= 0 and stop < size:
                jobs[stop].add(step)
    if not jobs:
        return
    history = deque(maxlen=1 + 2*max(max(steps) for steps in jobs.values()))
    for i, frame in enumerate(islice(frames, max(jobs)+1)):
        history.append(frame)
        for step in sorted(jobs.get(i, ())):
            ids = (i-2*step, i-step, i)
            yield ids, step, (history[-1-2*step], history[-1-step], frame)


def spaced_candidates(video, upstream, weights, requests, device="cpu", threads=4, batch_size=8):
    """Collect strong blobs for requested (frame, spacing) pairs without updating the tracker."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    requests = set(requests)
    results = {key: [] for key in requests}
    if not requests:
        return results
    _, _, prepare, predict = _detector(video, upstream, weights, device, threads)
    import torch

    with torch.inference_mode(), closing(decode_bgr_frames(video)) as frames:
        jobs = _spaced_windows(map(prepare, frames), len(video.timestamps_s), requests)
        while batch := list(islice(jobs, batch_size)):
            outputs = predict([window for _, _, window in batch])
            for n, (ids, step, _) in enumerate(batch):
                for offset, i in enumerate(ids):
                    if (i, step) in requests:
                        results[i, step].extend((float(x), float(y)) for x, y in outputs[n][offset][0]["xys"]
                                                if 0 <= x < video.width and 0 <= y < video.height)
    return results


def run_wasb(video: Video, upstream: Path, weights: Path, device: str = "cpu", threads: int = 4,
             *, peak_sink=None, candidate_sink=None, frame_reader=None, recovery_threshold: float | None = None) -> dict:
    if recovery_threshold is not None and not .1 <= recovery_threshold <= .5:
        raise ValueError("recovery peak threshold must be in [0.1, 0.5]")
    cfg, tracker, prepare, predict = _detector(video, upstream, weights, device, threads)
    import numpy as np
    import torch

    post_cfg = cfg["detector"]["postprocessor"]
    input_wh = (cfg["model"]["inp_width"], cfg["model"]["inp_height"])
    window_size = cfg["model"]["frames_in"]
    peaks = [[] for _ in video.timestamps_s] if recovery_threshold is not None else None
    window_start = 0

    def detect(window):
        nonlocal window_start
        outputs = predict([window])[0]
        for offset in range(cfg["model"]["frames_out"]):
            heatmap = outputs[offset][0]
            if peak_sink is not None or peaks is not None:
                from .recovery import weak_peaks
                weak = weak_peaks(heatmap["hm"], heatmap["trans"])
                if peaks is not None:
                    peaks[window_start + offset].extend(weak)
                if peak_sink is not None:
                    peak_sink(window_start + offset, weak)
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
        with torch.inference_mode(), closing((frame_reader or decode_bgr_frames)(video)) as frames:
            for frame_index, result in _selected_frames(map(prepare, frames), window_size, detect,
                                                        tracker, candidate_sink):
                x, y = float(result["x"]), float(result["y"])
                if result["visi"] and 0 <= x < video.width and 0 <= y < video.height:
                    points.append(BallPoint(frame_index, x, y, "measured"))
    finally:
        if needs_inf_alias:
            del np.Inf

    report = track_report(video, tuple(points), {
        "engine": "wasb-tennis",
        "upstream_revision": REVISION,
        "weights_sha256": WEIGHTS_SHA256,
        "input_width": input_wh[0],
        "input_height": input_wh[1],
        "stride": 1,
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
    if peaks is not None:
        from .recovery import recover
        return recover(report, peaks, recovery_threshold)
    return report
