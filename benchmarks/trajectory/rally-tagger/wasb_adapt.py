"""Experimental stereo-supervised WASB adaptation. Never overwrite the pinned model."""

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from snufspin.wasb import REVISION, WEIGHTS_SHA256, file_sha256
from torch.nn import functional as F

from score import index, read_rows

OUT = Path("wasb-adapt")
AUDIT = Path("audit-stereo")
TRAIN = ("train1", "train2")
CHECK = ("train3", "train4")
REVIEW = ("p2", "p3", "v4", "v5", "mar4", "mar9", "oct2", "test1", "test2")


def load(p):
    return json.loads(p.read_text())


def init():
    root = Path.home() / "Projects/snufspin-tracker-benchmark/upstream"
    src = root / "wasb" / "src"
    weights = root / "fpfilter/pretrained_weights/wasb_tennis_best.pth.tar"
    if (
        subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
        != REVISION
        or subprocess.check_output(["git", "-C", str(src), "status", "--porcelain", "--", "."])
        or file_sha256(weights) != WEIGHTS_SHA256
    ):
        raise ValueError("Wrong WASB source")
    sys.path.insert(0, str(src))
    try:
        from dataloaders import get_transform
        from detectors.postprocessor import TracknetV2Postprocessor
        from models import build_model
        from omegaconf import OmegaConf
        from trackers import build_tracker
    finally:
        sys.path.pop(0)
    cfg = {
        k: OmegaConf.load(src / "configs" / k / (v + ".yaml"))
        for k, v in zip(
            ("model", "detector", "dataloader", "tracker"),
            ("wasb", "tracknetv2", "default", "online"),
            strict=True,
        )
    }
    net = build_model(cfg)
    net.load_state_dict(
        torch.load(weights, map_location="cpu", weights_only=True)["model_state_dict"]
    )
    cv2.setNumThreads(1)
    return (
        net.eval().cuda(),
        get_transform,
        TracknetV2Postprocessor(cfg),
        lambda: build_tracker(cfg),
    )


def video_row(key):
    if key in TRAIN + CHECK:
        d = Path("../abcd") / key
        track = load(d / "track.json")
        return d / "clip.mp4", {
            "id": key,
            "frame_times_s": track["timestamps_s"],
            "video_sha256": track["video_sha256"],
            "camera": load(Path("../auto-paint") / (key + ".json"))["camera"],
        }
    if key not in REVIEW:
        raise ValueError("Not in development inventory")
    if key in ("p2", "p3", "v4", "v5"):
        folder = Path("../tripod/batch" if key.startswith("p") else "../validation")
        return folder / key / "clip.mp4", next(read_rows(folder / key / "input.jsonl"))
    r = index(read_rows(Path("../validation/regression/original/tracks.jsonl")))[key]
    path = (
        Path("../abcd") / key / "clip.mp4"
        if key.startswith("test")
        else Path.home()
        / "Projects/snufspin-rally.TWYmSZ/outputs/caltennis-pilot"
        / key
        / "clean.mp4"
    )
    return path, r


def frames(key, transform, indices=None):
    path, row = video_row(key)
    if row["id"] != key or file_sha256(path) != row["video_sha256"]:
        raise ValueError("Video mismatch " + key)
    cap = cv2.VideoCapture(str(path))
    size = row["camera"]["image_size_px"]
    try:
        for i in range(len(row["frame_times_s"])):
            if not cap.grab():
                raise ValueError("Truncated clip")
            if indices is not None and i not in indices:
                continue
            ok, img = cap.retrieve()
            if not ok or list(img.shape[1::-1]) != size:
                raise ValueError("Invalid image size")
            matrix = transform(img, (512, 288))
            warped = cv2.warpAffine(img, matrix, (512, 288))
            yield i, cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)
        if cap.grab():
            raise ValueError("Long clip")
    finally:
        cap.release()


def affine(row, transform, inv=0):
    w, h = row["camera"]["image_size_px"]
    return transform(np.empty((h, w, 3), np.uint8), (512, 288), inv=inv)


def prepare(key, transform):
    if key not in TRAIN:
        raise ValueError("February training clips only")
    _, row = video_row(key)
    xy = load(AUDIT / "full" / f"{key}-proxy.json")[0]
    times = row["frame_times_s"]
    matrix = affine(row, transform)
    # The same supported exposure can occupy any of the three WASB output planes.
    starts = sorted({int(i) - j for i in xy for j in range(3) if 0 <= int(i) - j < len(times) - 2})
    needed = {i + j for i in starts for j in range(3)}
    images = dict(frames(key, transform, needed))
    labels = np.full((len(starts), 3, 2), -100, dtype=np.float32)
    for n, i in enumerate(starts):
        for j in range(3):
            if str(i + j) in xy:
                labels[n, j] = matrix @ [*xy[str(i + j)], 1]
    order = sorted(images)
    batch = np.array([[i + j for j in range(3)] for i in starts])
    out = {
        "xy": torch.from_numpy(labels),
        "images": torch.from_numpy(np.stack([images[i] for i in order])),
        "idx": torch.from_numpy(np.searchsorted(order, batch)),
        "video_sha256": row["video_sha256"],
    }
    torch.save(out, OUT / f"{key}.pt")
    print(key, len(xy), len(order), len(starts), flush=True)


def inputs(images):
    x = images.float().div_(255)
    x = (x - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor([0.229, 0.224, 0.225])
    return x.permute(0, 1, 4, 2, 3).flatten(1, 2).contiguous()


def objective(logits, teacher, xy):
    # A short-tracked ball is positive. Preserve teacher probabilities off the
    # small marked area, including other balls and all unknown output planes.
    h, w = logits.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(h, device=xy.device), torch.arange(w, device=xy.device), indexing="ij"
    )
    d2 = (x - xy[..., 0, None, None]).square() + (y - xy[..., 1, None, None]).square()
    area = d2 <= 16.0
    valid = xy[..., 0] >= 0
    prior = teacher.sigmoid()
    # Center and soft boundary. Avoid erasing confident responses slightly off-center.
    target = torch.maximum(((6.25 - d2) / 3.0).sigmoid(), prior)
    label = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    weight = area * valid[..., None, None]
    fit = (label * weight).sum() / weight.sum().clamp_min(1)
    # A few overconfident pixels in a 512x288 map can introduce a false component.
    diff = (logits.sigmoid() - prior).square().masked_fill(area, 0.0)
    preserve = diff.flatten(2).topk(32, dim=2).values.mean()
    return fit + 5 * preserve


def train(net, steps):
    torch.manual_seed(914)
    frozen = copy.deepcopy(net).requires_grad_(False)
    net.requires_grad_(False)
    for module in [net.final_layers, net.stage4]:
        module.requires_grad_(True)
    opt = torch.optim.AdamW(
        [
            {"params": net.stage4.parameters(), "lr": 0.000025},
            {"params": net.final_layers.parameters(), "lr": 0.0002},
        ]
    )
    # Keep all normalization layers frozen, including their running statistics.
    data = [torch.load(OUT / f"{key}.pt", map_location="cuda", weights_only=True) for key in TRAIN]
    for step in range(1, steps + 1):
        d = data[step % 2]
        i = torch.randint(len(d["idx"]), (8,), device="cuda")
        x = inputs(d["images"][d["idx"][i]])
        xy = d["xy"][i]
        if torch.rand(()).item() < 0.5:
            x = x.flip(3)
            xy[..., 0] = torch.where(xy[..., 0] < 0, xy[..., 0], 511 - xy[..., 0])
        opt.zero_grad(set_to_none=True)
        cost = objective(net(x)[0], frozen(x)[0], xy)
        cost.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step in (40, 120, steps):
            state = {
                k: v.cpu()
                for k, v in net.state_dict().items()
                if k.startswith(("stage4.", "final_layers."))
            }
            torch.save(
                {"delta": state, "base": WEIGHTS_SHA256, "steps": step}, OUT / f"head-{step}.pt"
            )
            print(step, cost.item(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "train"])
    p.add_argument("--steps", type=int, default=240)
    args = p.parse_args()
    model, transform, _, _ = init()
    if args.action == "prepare":
        OUT.mkdir()
        for key in TRAIN:
            prepare(key, transform)
    else:
        train(model, args.steps)
