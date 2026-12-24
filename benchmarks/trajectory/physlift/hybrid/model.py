"""Offline event model. No association argmax or teacher forcing in the event path."""

import torch
import torch.nn.functional as F
from torch import nn

from proposals import DIM, PHYS, POSE, K


class Temporal(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, 3, dilation=dilation, padding=dilation)
        self.ff = nn.Sequential(nn.GELU(), nn.Dropout(0.12), nn.Linear(width, width))

    def forward(self, x, mask=None):
        h = self.norm(x)
        if mask is not None:
            h = h.masked_fill(~mask[..., None], 0)
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        return x + self.ff(h)


class Rally(nn.Module):
    def __init__(self, motion=False, width=80):
        super().__init__()
        self.motion = motion
        self.encode = nn.Sequential(nn.Linear(DIM, 48), nn.GELU(), nn.Linear(48, 48))
        self.empty = nn.Parameter(torch.randn(1, 1, 48) * 0.1)
        self.attend = nn.TransformerEncoderLayer(48, 4, 96, 0.1, batch_first=True, norm_first=True)
        self.temporal = nn.Sequential(
            nn.Linear(96, width),
            *(Temporal(width, d) for d in (1, 2, 4, 8, 16, 32)),
            nn.LayerNorm(width),
        )
        self.events = nn.Linear(width, 3)
        self.query = nn.Linear(width, 48)

    def forward(self, x):
        b, t, k, _ = x.shape
        x = x.clone()
        if not self.motion:
            x[..., PHYS] = 0
        if self.training:
            x[..., POSE] *= torch.rand(b, 1, 1, 1, device=x.device) > 0.45
        z = self.encode(x.flatten(0, 1))
        z = torch.cat([z, self.empty.expand(b * t, 1, -1)], 1)
        mask = F.pad(x[..., 0].flatten(0, 1) == 0, (0, 1), value=False)
        z = self.attend(z, src_key_padding_mask=mask)
        # Null-token attention and channel maxima provide two permutation-invariant views.
        pooled = torch.cat([z[:, -1], z.masked_fill(mask[..., None], -1e4).amax(1)], 1)
        h = self.temporal(pooled.view(b, t, -1))
        logits = (self.query(h).flatten(0, 1)[:, None] * z).sum(-1) / 48**0.5
        return self.events(h), logits.masked_fill(mask, -1e4).view(b, t, k + 1)


def objective(pred, y, ids):
    events, assoc = pred
    loss = F.binary_cross_entropy_with_logits(
        events, y.clamp_min(0), reduction="none", pos_weight=y.new_tensor([12, 10, 1])
    )
    terms = (loss * (y >= 0)).sum((0, 1)) / (y >= 0).sum((0, 1)).clamp_min(1)
    ce = F.cross_entropy(assoc.flatten(0, 1), ids.flatten(), ignore_index=-1, reduction="none")
    # Null-only empty frames would otherwise dilute association gradients.
    supported = (ids >= 0) & (assoc[:, :, :K].amax(2) > -1e3)
    return terms @ y.new_tensor([1, 0.45, 0.25]) + 0.4 * ce.sum() / supported.sum().clamp_min(1)
