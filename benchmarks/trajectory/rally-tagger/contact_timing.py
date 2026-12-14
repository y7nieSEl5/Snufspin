"""Learn a local contact-time score for each player using centered pose sequences."""

from bisect import bisect_left

import numpy as np
import torch
from torch import nn

from stroke_net import CHANNELS, mirror, sequences

# Each output sees 21 frames. Score 13 centers spaced 1/30 second apart.
PAD = 6


class TimingNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(CHANNELS, 32, 5),
            nn.GELU(),
            nn.Conv1d(32, 32, 5, dilation=2),
            nn.GELU(),
            nn.Dropout1d(0.12),
            nn.Conv1d(32, 24, 5, dilation=2),
            nn.GELU(),
            nn.Conv1d(24, 1, 1),
        )

    def forward(self, x):
        a, b = self.layers(torch.cat((x, mirror(x))).transpose(1, 2)).squeeze(1).chunk(2)
        return (a + b) / 2


SEEDS = (731, 732, 733)
MIN_GAP = 0.45
CUTOFF = 0.85


class TimingEnsemble(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x):
        return torch.stack([net(x) for net in self.models]).mean(0)


def load_timing(path):
    model = TimingEnsemble([TimingNet() for _ in SEEDS])
    with np.load(path, allow_pickle=False) as params:
        model.load_state_dict({k: torch.from_numpy(params[k]) for k in params.files})
    return model.eval()


@torch.inference_mode()
def timing(model, track, report, times):
    rows = sequences(track, report, times, PAD)
    output = [[] for _ in times]
    if not rows:
        return output
    data = torch.from_numpy(np.stack([r[3] for r in rows]))
    scores = []
    for x in data.split(256):
        masked = x.clone()
        masked[:, :, -3:] = 0
        scores.append(torch.stack(model(torch.cat((x, masked))).chunk(2), 1))
    for (i, player, side, _), z in zip(rows, torch.cat(scores).numpy(), strict=True):
        output[i].append((player, side, z))
    return output


def rescue_score(players, original):
    """Require centered evidence from the same player with and without the ball."""
    if not players:
        return None
    _, _, z = max(players, key=lambda row: row[2][:, PAD].min())
    if not np.all(np.isfinite(z)) or np.any(abs(z.argmax(1) - PAD) > 2):
        return None
    logit = float(z[:, PAD].min())
    confidence = 1 / (1 + np.exp(-np.clip(logit, -30, 30)))
    return float(confidence + 0.5 * min(original, 0.3))


def clear(times, t):
    i = bisect_left(times, t)
    return all(abs(t - u) >= MIN_GAP for u in times[max(0, i - 1) : i + 1])


def proposals(ratings, track, report, model):
    """Only evaluate rejected peaks clear of existing calls. Preserve the ball clock."""
    fixed = sorted(t for t, p in ratings if p >= 0.5)
    rejected = [(t, p) for t, p in ratings if p < 0.5 and clear(fixed, t)]
    views = timing(model, track, report, [t for t, _ in rejected])
    return [
        (t, q)
        for (t, p), people in zip(rejected, views, strict=True)
        if (q := rescue_score(people, p)) is not None
    ]


def additions(proposed, cutoff=CUTOFF):
    # Suppress competing rescues only, never suppress original calls.
    chosen = []
    for t, q in sorted(proposed, key=lambda r: (-r[1], r[0])):
        if q >= cutoff and all(abs(u - t) >= MIN_GAP for u, _ in chosen):
            chosen.append((t, min(q, 1.0)))
    return sorted(chosen)
