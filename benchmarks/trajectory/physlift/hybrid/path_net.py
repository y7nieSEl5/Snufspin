"""Factorized temporal processing over entire paths, then attention across paths."""

import torch
from torch import nn

from features import WIDTH
from model import Temporal


def local_support(anchor, x, index):
    """Per-stream observation and continuity densities over ±100 and ±300 ms."""
    batch, length, _ = anchor.shape

    def evidence(rows):
        # Only count actual observations. Columns 15/19 are the nearest same-path
        # backward/forward gaps in sixths of a second, with 1 for a missing link.
        seen = rows[..., 0] > 0
        linked = seen & (rows[..., 15] <= 0.45) & (rows[..., 19] <= 0.45)
        return torch.stack([seen, linked], -1).float()

    valid = index >= 0
    counts = x.new_zeros(batch * length, 2)
    counts.index_add_(0, index[valid], evidence(x)[valid])
    # Multiple coincident detections cover only one tick.
    ticks = torch.cat([evidence(anchor), counts.clamp_max(1).view(batch, length, 2)], -1)
    return torch.cat(
        [
            nn.functional.avg_pool1d(
                ticks.transpose(1, 2), 2 * r + 1, 1, r, count_include_pad=False
            )
            for r in (6, 18)
        ],
        1,
    ).transpose(1, 2)


class PathNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(WIDTH, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            *(Temporal(64, d) for d in (1, 2, 4, 8, 16, 32)),
        )
        self.salience = nn.Linear(64, 1)
        self.empty = nn.Parameter(torch.zeros(64))
        self.event = nn.Sequential(
            nn.Linear(64, 96),
            *(Temporal(96, d) for d in (1, 2, 4, 8, 16, 32, 64)),
            nn.LayerNorm(96),
            nn.Linear(96, 2),
        )

    def forward(self, x):
        # A single preselected path is one token per clock plus null.
        h = self.encoder(x)
        logit = self.salience(h).masked_fill(~x.any(-1, keepdim=True), -1e4)
        return self.event(self.empty + (h - self.empty) * logit.sigmoid())

    def paths(self, x, index, n, batch=1):
        """One independent row per tid. index maps local ticks to clip ticks, -1 for padding."""
        h = self.encoder[:3](x)
        for block in self.encoder[3:]:
            h = block(h, index >= 0)
        valid = (index >= 0) & x.any(-1)
        ids = index[valid]
        z = h[valid]
        logits = self.salience(z).flatten()
        # Softmax with a learned empty vector and a fixed zero null logit.
        peak = x.new_zeros(n).scatter_reduce(0, ids, logits, "amax")
        w = (logits - peak[ids]).exp()
        null = (-peak).exp()
        denom = null.index_add(0, ids, w)
        pooled = (null[:, None] * self.empty).index_add(0, ids, z * w[:, None])
        return (
            self.event((pooled / denom[:, None]).reshape(batch, n // batch, -1)).reshape(n, 2),
            w / denom[ids],
            null / denom,
        )


class AnchoredPathNet(PathNet):
    """Keep the entire selected path outside fragment softmax and track dropout."""

    def __init__(self):
        super().__init__()
        self.anchor = PathNet().requires_grad_(False).eval()
        # Four logits, eight local densities and fragment association confidence.
        self.blend = nn.Sequential(nn.Linear(13, 32), nn.GELU(), Temporal(32, 2), nn.Linear(32, 2))
        nn.init.zeros_(self.blend[-1].weight)
        nn.init.zeros_(self.blend[-1].bias)

    @torch.no_grad()
    def initialize(self, weights):
        self.anchor.load_state_dict(weights)
        for name in ("encoder", "event", "salience"):
            getattr(self, name).load_state_dict(getattr(self.anchor, name).state_dict())
        self.empty.copy_(self.anchor.empty)

    def train(self, mode=True):
        super().train(mode)
        self.anchor.eval()
        return self

    def combine(self, selected, fragments, support, null):
        shape = (*support.shape[:2], 2)
        features = torch.cat(
            [
                selected.reshape(shape),
                fragments.reshape(shape),
                support,
                (1 - null).reshape(*shape[:2], 1),
            ],
            -1,
        )
        # Start near the continuous path at >=30 observations/s and favor
        # fragments in anchor gaps. The temporal head can override either prior.
        density = 0.75 * support[..., :1] + 0.25 * support[..., 4:5]
        prior = 3 - 5 * (2 * density).clamp_max(1)
        weight = (prior + self.blend(features)).sigmoid().reshape_as(selected)
        return torch.lerp(selected, fragments, weight), weight
