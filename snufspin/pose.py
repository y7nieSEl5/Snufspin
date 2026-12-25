"""Batched COCO person detections in the original video pixel grid."""

from contextlib import closing, redirect_stdout
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
import sys

import numpy as np

from .court import DOUBLES_WIDTH, LENGTH, SERVICE_DISTANCE
from .tracking import file_sha256
from .video import Video, decode_bgr_frames


WEIGHTS_SHA256 = "29b17eaf3a3117cbea906090dbedf9159f7c6a49db58ec8b99ed2dfde1cf6eb2"


@dataclass(frozen=True)
class Pose:
    box: list[float]  # x1, y1, x2, y2 in source pixels
    confidence: float
    keypoints: list[list[float]]  # COCO order, (x, y, confidence)
    shirt: tuple[float, float, float] | None = None  # association only, never serialized
    kit: tuple = ()  # shorts, shoes and handle vicinity, transient


def _kit(image, p):
    """Sample reliable upper legs, ankles and the wrist end of each forearm."""
    height = p.box[3]-p.box[1]

    def region(first, last, fraction, radius):
        colors = []
        r = max(1, round(radius*height))
        for side in (0, 1):
            a, b = p.keypoints[first+side], p.keypoints[last+side]
            if min(a[2], b[2]) < .55:
                continue
            x, y = (round(a[i]+fraction*(b[i]-a[i])) for i in (0, 1))
            if r <= x < image.shape[1]-r and r <= y < image.shape[0]-r:
                patch = image[y-r:y+r+1, x-r:x+r+1]
                colors.append(patch.mean(axis=(0, 1))/255)
        return tuple(np.mean(colors, axis=0)) if colors else None

    return region(11, 13, .3, .025), region(13, 15, 1.08, .018), region(7, 9, 1.16, .018)


def with_shirt(image, p):
    """Sample the interior of the torso, away from the face and arms."""
    p = replace(p, kit=_kit(image, p))
    joints = [p.keypoints[i] for i in (5, 6, 11, 12)]
    if min(k[2] for k in joints) < .5:
        return p
    x, y = [round(sum(k[i] for k in joints) / 4) for i in (0, 1)]
    radius = max(1, round(.045 * (p.box[3] - p.box[1])))
    patch = image[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]
    if not patch.size:
        return p
    return replace(p, shirt=tuple(map(float, np.median(patch, axis=(0, 1)) / 255)))


def _predict_batches(frames, predict, batch_size):
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    frames = iter(frames)
    while batch := list(islice(frames, batch_size)):
        results = predict(batch)
        if len(results) != len(batch):
            raise ValueError("pose detector lost frames")
        for result in results:
            boxes = result.boxes.data.cpu().numpy()
            joints = result.keypoints.data.cpu().numpy()
            if joints.shape != (len(boxes), 17, 3):
                raise ValueError("expected 17 COCO keypoints per person")
            yield [Pose(box[:4].tolist(), float(box[4]), points.tolist())
                   for box, points in zip(boxes, joints)]


class PoseDetector:
    def __init__(self, weights: Path, device: str, image_size: int, batch_size: int):
        if image_size <= 0 or image_size % 32 or batch_size < 1:
            raise ValueError("use a positive batch size and image size divisible by 32")
        if not weights.is_file() or file_sha256(weights) != WEIGHTS_SHA256:
            raise ValueError("expected the official yolo11m-pose.pt checkpoint (see README.md)")
        # Keep first-run settings messages out of the JSON stream on stdout.
        with redirect_stdout(sys.stderr):
            try:
                import torch
                import ultralytics
            except ImportError as error:
                raise ValueError("install requirements-players.txt to run player detection") from error
            self.model = ultralytics.YOLO(str(weights.resolve()), task="pose")
        self.batch_size = batch_size
        self.options = dict(device=torch.device(device), imgsz=image_size, conf=0.25, half=device == "cuda",
                            rect=True, verbose=False, save=False)
        self.source = dict(engine="yolo11m-pose", weights_sha256=WEIGHTS_SHA256,
                           ultralytics=ultralytics.__version__, batch_size=batch_size, **self.options)
        self.source["device"] = device

    def frames(self, video: Video, camera=None):
        crop = distant_crop(video, camera)
        self.source["distant_crop_xyxy_px"] = crop

        def predict(batch):
            with redirect_stdout(sys.stderr):
                return self.model.predict(batch, **self.options)

        with closing(decode_bgr_frames(video)) as frames:
            images = (np.frombuffer(frame, np.uint8).reshape(video.height, video.width, 3)
                      for frame in frames)
            while batch := list(islice(images, self.batch_size)):
                whole = list(_predict_batches(batch, predict, self.batch_size))
                if crop is None:
                    for im, poses in zip(batch, whole):
                        yield [with_shirt(im, p) for p in poses]
                    continue
                x, y, right, bottom = crop
                tiles = [im[y:bottom, x:right] for im in batch]
                zoom = _predict_batches(tiles, predict, self.batch_size)
                for im, original, tile in zip(batch, whole, zoom, strict=True):
                    poses = merge_views(original, tile, crop, video)
                    yield [with_shirt(im, p) for p in poses]


def distant_crop(video, camera):
    """Magnify small players behind the service line on the distant end."""
    if camera is None:
        return None
    xs = [LENGTH / 2 + SERVICE_DISTANCE, LENGTH + 5]
    if camera.center[0] > LENGTH / 2:
        xs = [LENGTH - x for x in xs]
    corners = [[x, y, z] for x in xs for y in (-1.5, DOUBLES_WIDTH + 1.5) for z in (0, 2.5)]
    if min(camera.depth(corners)) <= 0:
        return None
    pixels = camera.project(corners)
    pad = .055 * video.width
    x, y = np.floor(pixels.min(axis=0) - pad).astype(int)
    r, b = np.ceil(pixels.max(axis=0) + pad).astype(int)
    x, y, r, b = max(0, x), max(0, y), min(video.width, r), min(video.height, b)
    if min(r - x, b - y) < 32 or max(r - x, b - y) > .85 * max(video.width, video.height):
        return None
    return list(map(int, (x, y, r, b)))


def _duplicate(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    areas = [(r - l) * (d - u) for l, u, r, d in (a, b)]
    return intersection > .45 * (sum(areas) - intersection) or intersection > .8 * min(areas)


def merge_views(original, tile, crop, video):
    x, y, right, bottom = crop
    merged = original.copy()
    guard = max(3, .04 * min(right - x, bottom - y))
    for p in tile:
        l, t, r, b = p.box
        # A cut introduced by our crop is not evidence of off-screen play.
        if ((x > 0 and l < guard) or (y > 0 and t < guard)
                or (right < video.width and r > right - x - guard)
                or (bottom < video.height and b > bottom - y - guard)):
            continue
        # A foreground torso can end a few pixels above the crop edge
        # with high person confidence but no detected lower body.
        if (bottom < video.height and b > .85 * (bottom - y)
                and max(p.keypoints[i][2] for i in (15, 16)) < .35):
            continue
        merged.append(Pose([l + x, t + y, r + x, b + y], p.confidence,
                           [[u + x, v + y, score] for u, v, score in p.keypoints]))
    kept = []
    for pose in sorted(merged, key=lambda p: -p.confidence):
        if not any(_duplicate(pose.box, other.box) for other in kept):
            kept.append(pose)
    return kept
