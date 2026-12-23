"""Fixed training budget. No access to the gate labels or predictions."""

import sys

import numpy as np
import torch
from torch.nn import functional as F

from features import POSE, WIDTH
from path_net import PathNet

LENGTH = 480


class Windows:
    def __init__(self, key):
        self.data = torch.tensor(np.load(key + ".npy"), device="cuda", dtype=torch.float32)
        self.size = torch.tensor(np.load(key + "-sizes.npy"), device="cuda")
        self.offset = self.size.cumsum(0) - self.size
        assert torch.isfinite(self.data).all()

    def sample(self, n):
        idx = torch.multinomial(self.size.float(), n, replacement=True)
        lengths = self.size[idx, None]
        starts = ((lengths - LENGTH + 1).clamp_min(1) * torch.rand(n, 1, device="cuda")).long()
        j = starts + torch.arange(LENGTH, device="cuda")
        pad = j >= lengths
        data = self.data[self.offset[idx, None] + j.minimum(lengths - 1)]
        data.masked_fill_(pad[..., None], 0.0)
        data[..., WIDTH:].masked_fill_(pad[..., None], -1.0)
        return data


def augment(x):
    n, t, _ = x.shape
    mirror = torch.rand(n, 1, 1, device=x.device) < 0.5
    # Reflect world Y, including the camera, court intersection and each velocity.
    axes = [3, 6, 9, 13, 17, 21, 25, 29, 33]
    x[:, :, axes] *= 1.0 - 2.0 * mirror.float()
    x[:, :, POSE] *= torch.rand(n, 1, 1, device=x.device) > 0.45
    start = torch.randint(t, (n, 1), device=x.device)
    dt = torch.arange(t, device=x.device) - start
    length = torch.randint(3, 16, (n, 1), device=x.device)
    x.masked_fill_(((dt >= 0) & (dt < length))[..., None], 0)


def fit(net, syn, seed, real=None):
    steps, lr = (600, 0.00028) if real else (2400, 0.001)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.04, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=steps, pct_start=0.08
    )
    for i in range(steps):
        batch = torch.cat([syn.sample(16), real.sample(16)]) if real else syn.sample(32)
        x, y = batch[:, :, :WIDTH], batch[:, :, WIDTH:]
        augment(x)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(x)
            raw = F.binary_cross_entropy_with_logits(
                pred, y.clamp_min(0), pos_weight=y.new_tensor([12, 10]), reduction="none"
            )
            loss = (raw * (y >= 0)).sum() / (y >= 0).sum().clamp_min(1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if (i + 1) % 200 == 0:
            print(seed, i + 1, float(loss.detach()), flush=True)
            assert torch.isfinite(loss)


if __name__ == "__main__":
    seed = int(sys.argv[1])
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    model = PathNet().cuda()
    syn = Windows("syn")
    fit(model, syn, seed)
    fit(model, syn, seed, Windows("real"))
    torch.save(model.state_dict(), f"gate-{seed}.pt")
