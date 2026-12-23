"""Factorized temporal processing over entire paths, then attention across paths."""

import torch
from torch import nn

from features import WIDTH
from model import Temporal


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
        # A separate per-event weight can favor fragments when the anchor is uncertain.
        self.blend = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 2))
        nn.init.zeros_(self.blend[-1].weight)
        nn.init.constant_(self.blend[-1].bias, -2.0)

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

    def combine(self, selected, fragments):
        weight = self.blend(torch.cat([selected, fragments], dim=-1)).sigmoid()
        return torch.lerp(selected, fragments, weight)
