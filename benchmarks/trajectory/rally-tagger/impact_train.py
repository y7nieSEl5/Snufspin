"""Stereo detector trial with difficult examples and a penalty for competing peaks."""

import argparse
import copy

import torch
from torch.nn import functional as F

from impact_stereo import DATA
from stereo_batch import PAIRS
from wasb_adapt import CHECK, REVIEW, TRAIN, WEIGHTS_SHA256, init, inputs, objective
from wasb_replay_head import adapted, replay

MODEL = DATA.parent / "hard"


def adverse(logits, xy):
    """Penalize only strong competitors well outside a known positive disk."""
    h, w = logits.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(h, device=xy.device), torch.arange(w, device=xy.device), indexing="ij"
    )
    distance = (x - xy[..., 0, None, None]).square() + (y - xy[..., 1, None, None]).square()
    valid = xy[..., 0] >= 0
    far = logits.masked_fill(distance <= 64, -torch.inf)
    maxima = far.flatten(2).topk(16, dim=2).values
    # Only explicitly supported planes. Softly discourage strong competing peaks.
    loss = F.softplus(maxima + 0.5).mean(-1)
    return (loss * valid).sum() / valid.sum().clamp_min(1)


def train(net):
    MODEL.mkdir(exist_ok=True)
    torch.manual_seed(915)
    frozen = copy.deepcopy(net).requires_grad_(False)
    net.requires_grad_(False)
    opt = torch.optim.AdamW(
        [
            {"params": net.stage4.requires_grad_(True).parameters(), "lr": 2.5e-5},
            {"params": net.final_layers.requires_grad_(True).parameters(), "lr": 0.0002},
        ]
    )
    keys = [name for k in TRAIN for name in [k, *[f"{k}-{j}" for j, _ in PAIRS[k][2]]]]
    data = [torch.load(DATA / (k + ".pt"), map_location="cuda", weights_only=True) for k in keys]
    for step in range(320):
        d = data[step % len(data)]
        i = torch.multinomial(d["weight"], 8, replacement=True)
        x = inputs(d["images"][d["idx"][i]])
        xy = d["xy"][i]
        if torch.rand(()).item() < 0.5:
            x = x.flip(3)
            xy[..., 0] = torch.where(xy[..., 0] < 0, xy[..., 0], 511 - xy[..., 0])
        opt.zero_grad(set_to_none=True)
        logits = net(x)[0]
        penalty = adverse(logits, xy)
        fit = objective(logits, frozen(x)[0], xy)
        (fit + 0.25 * penalty).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if (step + 1) % 40 == 0:
            print(step + 1, fit.item(), penalty.item(), flush=True)
    delta = {
        k: v.cpu()
        for k, v in net.state_dict().items()
        if k.startswith(("stage4.", "final_layers."))
    }
    with (MODEL / "head.pt").open("xb") as stream:
        torch.save({"base": WEIGHTS_SHA256, "delta": delta, "steps": 320}, stream)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "replay"))
    p.add_argument("--keys", nargs="+", choices=REVIEW + CHECK)
    a = p.parse_args()
    model, transform, post, tracker = init()
    if a.action == "train":
        train(model)
    else:
        hard = adapted(model, MODEL / "head.pt")
        for key in a.keys or CHECK + REVIEW:
            replay(key, {"hard": hard}, transform, post, tracker, MODEL)
