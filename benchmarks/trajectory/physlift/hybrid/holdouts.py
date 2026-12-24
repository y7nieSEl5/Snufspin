"""Six disjoint test groups. Rotate the calibration group before seeing predictions."""

import os
import sys
from pathlib import Path

import numpy as np
import torch

import compete
from data import LIVE, read
from features import WIDTH
from fit_gate import Windows, fit
from path_net import PathNet
from prepare_gate import save
from train import GROUPS

SEEDS = (801, 802)


def split(group, keys):
    calibration = GROUPS[(GROUPS.index(group) + 1) % len(GROUPS)]
    test = sorted(k for k in keys if k[0] in group)
    dev = sorted(k for k in keys if k[0] in calibration)
    train = sorted(set(keys) - set(test) - set(dev))
    assert test and dev and train and len(test) + len(dev) + len(train) == len(keys)
    return train, dev, test


def setup():
    refs = read(LIVE / "meta.json")["refs"]
    assert len(refs) == 29 and sum(len(r["truth"]) for r in refs.values()) == 690
    auxiliary = np.split(np.load("auxiliary.npy"), np.load("auxiliary-sizes.npy").cumsum()[:-1])
    assert len(auxiliary) == 4
    for group in GROUPS:
        train, dev, test = split(group, refs)
        print(group, train, dev, test, flush=True)
        Path(group).mkdir(exist_ok=True)
        save(group + "/real", auxiliary + [np.load(k + ".npy") for k in train])
    np.testing.assert_array_equal(np.load("p/real.npy"), np.load("real.npy"))


def selected(seed):
    # Clone the purely synthetic state, including the optimizer-independent RNG streams.
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    model = PathNet().cuda()
    syn = Windows("syn")
    fit(model, syn, seed)
    init = {k: v.clone() for k, v in model.state_dict().items()}
    cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
    for group in GROUPS:
        model.load_state_dict(init)
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu)
        print("fine-tune", group, seed, flush=True)
        fit(model, syn, seed, Windows(group + "/real"))
        torch.save(model.state_dict(), Path(group) / f"gate-{seed}.pt")


def stage():
    for glob, count in [("paths-??.npz", 29), ("hy-*.npz", 3072), ("pair-*.npz", 244)]:
        files = sorted(Path().glob(glob))
        assert len(files) == count
        for path in files:
            with np.load(path) as d:
                assert len(d["anchor"]) == len(d["y"])
                assert np.isfinite(d["anchor"]).all() and np.isfinite(d["x"]).all()
                if path.name.startswith("paths-"):
                    key = path.stem[6:]
                    np.testing.assert_array_equal(d["anchor"], np.load(key + ".npy")[:, :WIDTH])
                    assert np.isin(d["x"][:, 40], np.array([0, 1 / 3, 2 / 3], dtype="f")).all()
            for group in GROUPS:
                (Path(group) / path).symlink_to(Path("..") / path)


def adapt(group, seed, hit_weight=12):
    train, _, _ = split(group, read(LIVE / "meta.json")["refs"])
    os.chdir(group)
    compete.train(seed, set(train), hit_weight)


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "setup":
        setup()
    elif action == "selected":
        selected(int(args[0]))
    elif action == "stage":
        stage()
    elif action == "adapt":
        adapt(args[0], int(args[1]), int(args[2]) if len(args) > 2 else 12)
    else:
        raise ValueError(action)
