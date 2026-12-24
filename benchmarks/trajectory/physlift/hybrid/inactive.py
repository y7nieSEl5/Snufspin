"""Score the reserved March 22 downtime after all models have been frozen."""

from pathlib import Path

import numpy as np
import torch

from simulate import inactive
from train import GROUPS, Rally, keys, predict

if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    inactive()
    for arm in "ABCDEFG":
        net = Rally(arm == "G").cuda()
        for group in GROUPS:
            root = Path(arm) / group
            weight = Path(arm + ".pt") if arm in "BC" else root / "model.pt"
            net.load_state_dict(torch.load(weight, weights_only=True))
            for key in keys("off-*"):
                np.savez(root / key, **predict(net, key))
