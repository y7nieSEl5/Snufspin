"""Batched COCO person detections in the original video pixel grid."""

from contextlib import closing, redirect_stdout
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
import sys

import numpy as np

from .tracking import file_sha256
from .video import Video, decode_bgr_frames


WEIGHTS_SHA256 = "29b17eaf3a3117cbea906090dbedf9159f7c6a49db58ec8b99ed2dfde1cf6eb2"


@dataclass(frozen=True)
class Pose:
    box: list[float]  # x1, y1, x2, y2 in source pixels
    confidence: float
    keypoints: list[list[float]]  # COCO order, (x, y, confidence)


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
                import ultralytics
            except ImportError as error:
                raise ValueError("install requirements-players.txt to run player detection") from error
            self.model = ultralytics.YOLO(str(weights.resolve()), task="pose")
        self.batch_size = batch_size
        self.options = dict(device=device, imgsz=image_size, conf=0.25, half=device == "cuda",
                            rect=True, verbose=False, save=False)
        self.source = dict(engine="yolo11m-pose", weights_sha256=WEIGHTS_SHA256,
                           ultralytics=ultralytics.__version__, batch_size=batch_size, **self.options)

    def frames(self, video: Video):
        def predict(batch):
            with redirect_stdout(sys.stderr):
                return self.model.predict(batch, **self.options)

        with closing(decode_bgr_frames(video)) as frames:
            images = (np.frombuffer(frame, np.uint8).reshape(video.height, video.width, 3)
                      for frame in frames)
            yield from _predict_batches(images, predict, self.batch_size)
