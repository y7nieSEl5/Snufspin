"""Fixed-budget pilot. One synthetic initialization per source, independent fold restarts."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from data import nearest
from model import Rally, objective
from proposals import K

GROUPS = ("p", "t", "v", "bc", "ud", "e")
LENGTH = 128


def keys(pattern):
    return sorted(p.stem for p in Path(".").glob(pattern + ".npz"))


def load(key):
    with np.load(key + ".npz") as d:
        return {name: d[name] for name in ("t", "x", "y", "identity")}


class Windows:
    """Draw windows uniformly by time, with no cross-recording concatenation."""

    def __init__(self, names):
        self.names = names
        records = [load(k) for k in names]
        self.weights = torch.tensor(
            [max(0.1, r["t"][-1] - r["t"][0]) for r in records], device="cuda"
        )
        data, starts, sizes = [], [], []
        offset = 0
        for r in records:
            t = r["t"]
            ids = nearest(t, np.arange(t[0], t[-1], 1 / 30))
            z = np.concatenate(
                [r["x"][ids].reshape(len(ids), -1), r["y"][ids], r["identity"][ids, None]], 1
            ).astype("f")
            starts.append(offset)
            sizes.append(len(z))
            offset += len(z)
            data.append(z)
        self.z = torch.tensor(np.concatenate(data), device="cuda")
        self.starts = torch.tensor(starts, device="cuda")
        self.sizes = torch.tensor(sizes, device="cuda")

    def sample(self, n):
        w = torch.multinomial(self.weights, n, replacement=True)
        size = self.sizes[w, None]
        begin = ((size - LENGTH).clamp_min(0) + 1) * torch.rand(n, 1, device="cuda")
        ix = (
            begin.long() + torch.arange(LENGTH, device="cuda") - ((LENGTH - size) // 2).clamp_min(0)
        )
        outside = (ix < 0) | (ix >= size)
        z = self.z[self.starts[w, None] + ix.clamp_min(0).minimum(size - 1)]
        z[outside.unsqueeze(-1).expand_as(z)] = 0
        z[:, :, -4:].masked_fill_(outside[..., None], -1)
        return z


def fit(net, batches, steps, lr, seed):
    torch.manual_seed(seed)
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.04, fused=True)
    for step in range(steps):
        z = torch.cat([source.sample(count) for source, count in batches])
        x = z[:, :, :-4].reshape(len(z), LENGTH, K, -1)
        y, ids = z[:, :, -4:-1], z[:, :, -1].long()
        # Whole-frame gaps independent of labels. With no observations the only option is null.
        drop = torch.rand(*ids.shape, device="cuda") < 0.12
        x.masked_fill_(drop[..., None, None], 0)
        ids = torch.where(drop & (ids >= 0), K, ids)
        opt.zero_grad(set_to_none=True)
        loss = objective(net(x), y, ids)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    print("final minibatch loss", float(loss.detach()), flush=True)


@torch.no_grad()
def predict(net, key):
    net.eval()
    r = load(key)
    return predict_record(net, r)


@torch.no_grad()
def predict_record(net, r):
    net.eval()
    t = r["t"]
    # Evaluate both phases for high-rate data, retaining the original exposure identity.
    logits = np.empty((len(t), 3))
    scores = np.empty((len(t), K + 1))
    x = torch.tensor(r["x"], device="cuda")
    stride = max(1, round(1 / np.median(np.diff(t)) / 30))
    torch.cuda.synchronize()
    start = time.perf_counter()
    for phase in range(stride):
        event, assoc = net(x[None, phase::stride])
        logits[phase::stride] = event[0].sigmoid().cpu().numpy()
        scores[phase::stride] = assoc[0].softmax(-1).cpu().numpy()
    return dict(events=logits, association=scores, ms=(time.perf_counter() - start) * 1000)


def run(a):
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    net = Rally(a.arm == "G").cuda()
    print("parameters", sum(p.numel() for p in net.parameters()), flush=True)
    source = "base" if a.arm in "BD" else "mix"
    pre = "B" if source == "base" else "C"
    syn = Windows(keys(source + "-*")) if a.arm != "A" else None
    if a.arm in "BC":
        fit(net, [(syn, 16)], a.pretrain, 0.001, a.seed)
        torch.save(net.state_dict(), a.arm + ".pt")
    if a.arm == "G":
        # Match F's training schedule, exposing physical features from the first update.
        fit(net, [(syn, 16)], a.pretrain, 0.001, a.seed)
        torch.save(net.state_dict(), "motion.pt")
    stereo = Windows(keys("st-*")) if a.arm in "FG" else None
    real = keys("[ptvbcude][0-9]")
    assert len(real) == 29
    for group in GROUPS:
        if a.hold and group != a.hold:
            continue
        train = [k for k in real if k[0] not in group and (not a.subset or k[0] in a.subset)]
        test = [k for k in real if k[0] in group]
        dest = Path(a.arm + a.subset) / group
        dest.mkdir(parents=True, exist_ok=True)
        if a.arm not in "BC":
            torch.manual_seed(a.seed)
            net = Rally(a.arm == "G").cuda()
            batches = [(Windows(train), 16 if a.arm == "A" else 8)]
            if syn:
                weight = "motion" if a.arm == "G" else pre
                net.load_state_dict(torch.load(weight + ".pt", weights_only=True))
                batches.append((syn, 8))
            if stereo:
                batches.append((stereo, 2))
            print(a.arm, group, train, flush=True)
            fit(net, batches, a.steps, 0.00035 if syn else 0.001, a.seed)
            torch.save(net.state_dict(), dest / "model.pt")
        predict(net, test[0])
        for k in test + [c for c in keys("click-*") if c[6] in group]:
            np.savez(dest / k, **predict(net, k))
        print("done", a.arm, group, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=list("ABCDEFG"))
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--pretrain", type=int, default=450)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--hold", choices=GROUPS)
    p.add_argument("--subset", default="")
    run(p.parse_args())
