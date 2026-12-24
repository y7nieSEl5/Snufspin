"""Freeze the specified two-seed ensemble using only development recordings."""

import argparse
import json
import shutil
from pathlib import Path

import compete
import numpy as np
import torch
from fit_gate import Windows, fit
from holdout_score import archive, candidates, model_pair, split, tune
from holdouts import GROUPS, SEEDS
from path_net import PathNet
from prepare_gate import save

from data import LIVE, read

TIMING = "soft0to35"
WEIGHT = 12


def calibrate(out):
    scorer = archive()
    refs = read(LIVE / "meta.json")["refs"]
    labels = {k: dict(r, hits_s=r["truth"]) for k, r in refs.items()}
    folds = {}
    pooled = {}
    for group in GROUPS:
        train, dev, test = split(group, refs)
        models = [model_pair(group, s)[1] for s in SEEDS]
        assert set(test).isdisjoint(train + dev) and set(test).isdisjoint(pooled)
        frames = {k: compete.predict(models, k, timing=TIMING) for k in test}
        pooled.update(candidates(scorer, labels, frames))
        folds[group] = {"train": train, "dev": dev, "test": test}
    assert set(pooled) == set(refs) and sum(len(t) for t, _ in pooled.values()) == 690
    threshold, f1 = tune(scorer, pooled)
    out.mkdir(exist_ok=True)
    (out / "oof-peaks.json").write_text(json.dumps(pooled))
    with (out / "policy.json").open("x") as f:
        json.dump(
            {
                "timing": TIMING,
                "classes": ["hit", "bounce", "net"],
                "hybrid_timelines": len(list(Path().glob("hy-*.npz"))),
                "hit_weight": WEIGHT,
                "seeds": SEEDS,
                "threshold": threshold,
                "rule": "Maximum pooled OOF hit F1, .05 to .99 in .01 steps; lowest tie",
                "oof_f1": f1,
                "folds": folds,
                "all_training_keys": sorted(refs),
            },
            f,
            indent=2,
        )


def all_inputs(out):
    refs = read(out / "policy.json")["all_training_keys"]
    aux = np.split(
        np.load("auxiliary.npy"), np.load("auxiliary-sizes.npy").cumsum()[:-1]
    )
    assert len(aux) == 4 and len(refs) == 29
    save("all-real", aux + [np.load(k + ".npy") for k in refs])


def train_all(out, seed):
    keys = read(out / "policy.json")["all_training_keys"]
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    net = PathNet().cuda()
    syn = Windows("syn")
    fit(net, syn, seed)
    fit(net, syn, seed, Windows("all-real"))
    torch.save(net.state_dict(), f"gate-{seed}.pt")
    compete.train(seed, set(keys), WEIGHT)
    shutil.copyfile(f"multi-{seed}.pt", out / f"multi-{seed}.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["calibrate", "all-inputs", "all-train"])
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS)
    a = p.parse_args()
    if a.stage == "calibrate":
        calibrate(a.out)
    elif a.stage == "all-inputs":
        all_inputs(a.out)
    else:
        train_all(a.out, a.seed)
