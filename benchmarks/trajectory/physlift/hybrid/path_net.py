"""Factorized temporal processing over entire paths, then attention across paths."""

import torch
from torch import nn

from features import ACTIVITY, WIDTH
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
        self.net_head = None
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
        features = self.event[:-1]((pooled / denom[:, None]).reshape(batch, n // batch, -1))
        events = self.event[-1](features)
        if self.net_head is not None:
            events = torch.cat([events, self.net_head(features)], -1)
        return events.reshape(n, -1), w / denom[ids], null / denom


class AnchoredPathNet(PathNet):
    """Keep the entire selected path outside fragment softmax and track dropout."""

    def __init__(self, net_events=True):
        super().__init__()
        self.anchor = PathNet().requires_grad_(False).eval()
        # Two streams each supply two side affinities and one court-footprint cue.
        self.context = nn.Sequential(
            nn.Linear(13 + 6 + ACTIVITY + int(net_events), 40),
            nn.GELU(),
            *(Temporal(40, d) for d in (1, 3, 9, 27)),
        )
        self.live = nn.Linear(40, 1)
        self.blend = nn.Sequential(nn.Linear(41, 32), nn.GELU(), nn.Linear(32, 2))
        self.hit_bias = nn.Linear(41, 1)
        self.offset = nn.Linear(41, 1)
        for head in (self.blend[-1], self.hit_bias, self.offset):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        self.net_head = nn.Linear(96, 1) if net_events else None

    @classmethod
    def from_checkpoint(cls, weights):
        model = cls(net_events="net_head.weight" in weights)
        model.load_state_dict(weights)
        return model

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

    def combine(self, selected, fragments, support, null, activity, ownership):
        shape = (*support.shape[:2], 2)
        a = selected.reshape(shape)
        f = fragments.reshape(*shape[:2], -1)
        context = self.context(
            torch.cat(
                [a, f, support, (1 - null).reshape(*shape[:2], 1), activity, ownership],
                -1,
            )
        )
        live = self.live(context)
        cues = torch.cat([context, live.sigmoid()], -1)
        weight = self.blend(cues).sigmoid()
        mixed = torch.lerp(a, f[..., :2], weight)
        hit = mixed[..., :1] + self.hit_bias(cues)
        events = [hit, mixed[..., 1:]]
        if self.net_head is not None:
            events.append(f[..., 2:3])
        return (
            torch.cat(events, -1).reshape(*selected.shape[:-1], len(events)),
            weight.reshape_as(selected),
            live.flatten(),
            self.offset(cues).tanh().flatten(),
        )


def court_ownership(anchor, x, index, association):
    def cues(rows):
        seen = rows[..., :1]
        proximity = (1 - rows[..., 35:39:2]) * rows[..., 36:39:2]
        # A ray-ground intersection is only a soft footprint cue for an airborne ball.
        footprint = (1 - (rows[..., 9].abs() - 1).clamp(0, 1)) * rows[..., 11]
        return torch.cat([proximity, footprint.unsqueeze(-1)], -1) * seen

    valid = (index >= 0) & x.any(-1)
    fragment = x.new_zeros(anchor.shape[0] * anchor.shape[1], 3)
    fragment.index_add_(0, index[valid], cues(x)[valid] * association[:, None])
    return torch.cat([cues(anchor), fragment.reshape(*anchor.shape[:2], 3)], -1)
