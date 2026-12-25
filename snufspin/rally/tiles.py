import sys

import numpy as np
import torch
from omegaconf import OmegaConf

from ..wasb import validate_assets


def load(upstream):
    src = upstream / "wasb/src"
    weights = upstream / "fpfilter/pretrained_weights/wasb_tennis_best.pth.tar"
    validate_assets(upstream / "wasb", weights)
    sys.path.insert(0, str(src))
    try:
        from models import build_model

        net = build_model({"model": OmegaConf.load(src / "configs/model/wasb.yaml")})
    finally:
        sys.path.pop(0)
    net.load_state_dict(
        torch.load(weights, map_location="cpu", weights_only=True)["model_state_dict"]
    )
    return net.eval().cuda()


def grid(w, h):
    for width, n in ((1088, 2), (736, 3)):
        height = width * 9 // 16
        for y in np.linspace(0, h - height, n, dtype=int):
            for x in np.linspace(0, w - width, n, dtype=int):
                yield int(x), int(y), width, height


def merge(points):
    kept = []
    for x, y, p in sorted(points, key=lambda q: -q[2]):
        if all((a - x) ** 2 + (b - y) ** 2 > 7**2 for a, b, _ in kept):
            kept.append([x, y, p])
    return kept[:32]
