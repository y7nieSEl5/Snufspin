"""Run the published RGB tennis models on unlabelled 60 fps excerpts."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np
import timm
import torch

CHECKPOINTS = {
    "002": ("040", "5949e3e869f20480f51d89c68514b3eda4399779d9d2ca20c9b78344b11c8e2c"),
    "008": ("041", "297cf7c4d68f7f89d0467c836fc594d0be40f08fc72669a37434cc31213782ac"),
}


def extract(video, folder):
    # Match upstream frames_as_jpg.py's aspect-preserving resize and JPEGs.
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not 59 < fps <= 60:
        raise ValueError(f"Expected a roughly 60 fps source, got {fps}")
    folder.mkdir(parents=True)
    n = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if n % 2 == 0:
            h, w = frame.shape[:2]
            image = cv2.resize(frame, (int(w / h * 224), 224))
            if not cv2.imwrite(str(folder / f"{n // 2:06d}.jpg"), image):
                raise OSError("Failed to write RGB frame")
        n += 1
    if n != int(capture.get(cv2.CAP_PROP_FRAME_COUNT)):
        raise ValueError(f"Short decode of {video}")
    capture.release()
    return dict(video=folder.name, fps=fps / 2, num_frames=(n + 1) // 2, events=[])


def main(spot, models, pilot, output):
    sys.path.insert(0, str(spot.resolve()))
    from dataset.frame import ActionSpotVideoDataset
    from train_e2e import E2EModel, evaluate
    from util.dataset import load_classes

    class Unlabelled(ActionSpotVideoDataset):
        # The upstream evaluator asks for labels even with calc_stats=False.
        # Provide a dummy vector, avoiding its deprecated use of np.int.
        def get_labels(self, video):
            return np.zeros(lengths[video], dtype=np.int64)

    cv2.setNumThreads(1)
    frames = output / "frames"
    split = output / "videos.json"
    if not split.exists():
        videos = [extract(pilot / key / "clean.mp4", frames / key)
                  for key in ("mar4", "oct2", "mar9")]
        split.write_text(json.dumps(videos, indent=2) + "\n")
    lengths = {v["video"]: v["num_frames"] for v in json.loads(split.read_text())}
    classes = load_classes(str(spot / "data/tennis/class.txt"))
    for size, (epoch, digest) in CHECKPOINTS.items():
        folder = models / f"tennis_rny{size}gsm_gru_rgb"
        checkpoint = folder / f"checkpoint_{epoch}.pt"
        config = json.loads((folder / "config.json").read_text())
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected weights for {size}")
        length = config["clip_len"]
        # The full checkpoint replaces all parameters. Skip the unused
        # ImageNet download during construction, then load strictly upstream.
        create = timm.create_model
        with patch.object(timm, "create_model", lambda name, pretrained: create(name, pretrained=False)):
            model = E2EModel(len(classes) + 1, config["feature_arch"], config["temporal_arch"],
                             length, config["modality"], multi_gpu=config["gpu_parallel"])
        model.load(torch.load(checkpoint, map_location="cpu", weights_only=True))
        dataset = Unlabelled(classes, split, str(frames), config["modality"], length,
                             overlap_len=length // 2, crop_dim=config["crop_dim"])
        evaluate(model, dataset, "PILOT", classes, str(output / size), calc_stats=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("spot", "models", "pilot", "output"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
