"""Ball-only temporal serve phase model and reproducible synthetic training."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

PHASES = ("other", "preparation", "toss", "contact", "aborted")
GRID = np.arange(-12, 61) / 30
WEIGHTS = Path(__file__).with_name("service-phase.npz")


def features(xy, seen):
    # Translation invariant, with an explicit mask and interpolation only for differences.
    mid = xy[:, 12:13]
    delta = xy - mid
    speed = np.gradient(xy, axis=1)
    return np.concatenate(
        [np.clip(delta * 6, -3, 3), np.clip(speed * 65, -3, 3), seen[:, :, None]],
        axis=-1,
    ).astype(np.float32)


def synthetic(rng, n):
    def draw(a, b):
        return rng.uniform(a, b, (n, 1))

    mode = rng.integers(0, 7, (n, 1))
    serve = mode < 3
    abort = mode == 2
    t = GRID[None, :] - draw(-0.12, 0.12)
    apex = draw(0.43, 0.98)
    hit = apex * draw(1.02, 1.59)
    scale = np.exp(draw(np.log(0.019), np.log(0.19)))
    vx = draw(-0.9, 0.9)
    # An approximately fixed-depth toss, followed by a perspective-changing flight.
    a = np.maximum(t, 0)
    # Some unstruck tosses are caught. Others fall and bounce near the server.
    bounce = abort & (draw(0, 1) < 0.6)
    landing = 2 * apex + draw(0.02, 0.2)
    a = np.where(
        abort, np.minimum(a, np.where(bounce, landing, 2 * apex)), np.minimum(a, hit)
    )
    x = a * vx
    y = 4.905 * a * (a - 2 * apex)
    y += np.where(
        bounce,
        -5 * apex * np.maximum(0, t - landing)
        + 4.905 * np.maximum(0, t - landing) ** 2,
        0,
    )
    x += np.where(abort, draw(-0.45, 0.45) * a**2, 0)
    launch = np.maximum(0, t - hit)
    direction = rng.choice([-1, 1], (n, 1))
    depth = 1 + np.where(direction > 0, draw(0.9, 3.2), -draw(0.32, 0.84)) * launch
    depth = np.maximum(0.28, depth)
    x = np.where(abort, x, x + draw(-11, 11) * launch / depth)
    y = np.where(abort, y, y + (draw(1, 7) * launch + 4.905 * launch**2) / depth)
    # Hard negatives include descending returns, bounces, high lobs and stationary clutter.
    dt = t - draw(-0.25, 0.7)
    other_x = draw(-8, 8) * dt
    other_y = draw(-11, 7) * dt + 4.905 * dt**2
    other_y = np.where(mode == 4, -abs(dt) * draw(1, 9) + 4.905 * dt**2, other_y)
    other_x = np.where(mode == 5, draw(-0.4, 0.4) * dt, other_x)
    other_y = np.where(mode == 5, draw(-0.4, 0.4) * dt, other_y)
    other_x = np.where(mode == 6, other_x * 0.14, other_x)
    x = np.where(serve, x, other_x)
    y = np.where(serve, y, other_y)
    xy = np.stack([x, y], -1) * scale[:, :, None]
    xy += rng.normal(size=xy.shape) * draw(0.0004, 0.004)[:, :, None]
    # Contiguous occlusions, dropped observations, occasional distractors.
    visible = (rng.random(t.shape) > draw(0, 0.38)) & (
        abs(t - draw(-0.15, 1.65)) > draw(0, 0.13)
    )
    visible &= (t >= draw(-0.4, 0.14)) | (draw(0, 1) < 0.15)
    visible &= ~(abort & ~bounce & (t > 2 * apex + draw(-0.2, 0.15)))
    visible &= (t < hit + draw(0.21, 1.3)) | abort | ~serve
    visible &= (abs(xy) < 0.7).all(2)
    # Simulate intermittent switches before release and after the first flight.
    switches = ((t < -0.03) | (t > hit + 0.4)) & ~abort & (draw(0, 1) < 0.45)
    visible |= switches
    xy += rng.uniform(-0.6, 0.6, (n, 1, 2)) * switches[:, :, None]
    xy += rng.normal(size=xy.shape) * 0.06 * (rng.random(t.shape) < 0.009)[:, :, None]
    y = np.where(serve & (t < 0), 1, 0)
    y = np.where(serve & (t >= 0) & (t < hit), 2, y)
    y = np.where(abort & (t >= apex) & (t < 2 * apex + 0.12), 4, y)
    y = np.where(serve & ~abort & (abs(t - hit) <= 0.066), 3, y)
    for i, mask in enumerate(visible):
        ix = np.flatnonzero(mask)
        if not len(ix):
            xy[i] = 0
            y[i] = 0
        else:
            for j in range(2):
                xy[i, :, j] = np.interp(GRID, GRID[ix], xy[i, ix, j])
    return features(xy, visible), y


def model():
    return nn.Sequential(
        nn.Conv1d(5, 24, 5, padding=2),
        nn.GELU(),
        *[
            layer
            for d in (2, 4, 8, 4, 2)
            for layer in (nn.Conv1d(24, 24, 5, padding=2 * d, dilation=d), nn.GELU())
        ],
        nn.Conv1d(24, len(PHASES), 1),
    )


def train(dest, steps=1400):
    torch.manual_seed(71)
    rng = np.random.default_rng(71)
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    loss = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0, 1.0, 6.0, 2.0]))
    for i in range(steps):
        x, y = synthetic(rng, 96)
        logits = net(torch.from_numpy(x).transpose(1, 2))
        value = loss(logits, torch.from_numpy(y))
        opt.zero_grad()
        value.backward()
        opt.step()
        if i % 200 == 0:
            print(i, value.item(), flush=True)
    np.savez(dest, **{k: v.numpy() for k, v in net.state_dict().items()})


def load(path=WEIGHTS):
    net = model()
    with np.load(path) as f:
        net.load_state_dict({k: torch.from_numpy(v) for k, v in f.items()})
    return net.eval()


@torch.inference_mode()
def evaluate(net, track, starts):
    ts = np.array([q["time_s"] for q in track["samples"]])
    if not len(ts) or not len(starts):
        return np.zeros((len(starts), len(GRID), len(PHASES)))
    cam = track["camera"]
    xy = (
        np.asarray([q["pixel"] for q in track["samples"]]) - cam["principal_px"]
    ) / cam["focal_px"]
    grid = np.asarray(starts)[:, None] + GRID
    i = ts.searchsorted(grid)
    seen = (
        np.minimum(
            abs(ts[np.maximum(0, i - 1)] - grid),
            abs(ts[np.minimum(i, len(ts) - 1)] - grid),
        )
        <= 0.019
    )
    # Constant fill beyond the last local observation as in synthetic training.
    arr = np.zeros((*grid.shape, 2))
    for j, g in enumerate(grid):
        mask = (g[0] - 0.019 <= ts) & (ts <= g[-1] + 0.019)
        if mask.any():
            for k in range(2):
                arr[j, :, k] = np.interp(g, ts[mask], xy[mask, k])
    return (
        net(torch.from_numpy(features(arr, seen)).transpose(1, 2))
        .softmax(1)
        .transpose(1, 2)
        .numpy()
    )


if __name__ == "__main__":
    import sys

    torch.set_num_threads(2)
    train(Path(sys.argv[1]))
