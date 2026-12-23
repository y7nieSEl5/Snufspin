"""Apply the frozen ensemble to label-free clips and seal paired calls."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from activity_context import activity, save
from compete import predict
from data import ROOT, read
from dense import DIR, detect
from features import RATE, WIDTH
from holdout_score import archive
from path_net import AnchoredPathNet
from prepare_gate import real, bodies
from tiles import load
from tracks import detectors, pack, store

def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    root = Path("blind")
    DIR["f"] = (root / "raw").resolve()
    frozen = Path("frozen-model")
    policy = read(frozen / "policy.json")
    models = []
    for seed in policy["seeds"]:
        model = AnchoredPathNet().cuda().eval()
        model.load_state_dict(torch.load(frozen / f"multi-{seed}.pt", weights_only=True))
        models.append(model)
    tiles = None
    scorer = archive()
    sealed = {}
    for k in read(root / "plan.json"):
        folder = DIR["f"] / k
        row = read(folder / "contact.jsonl")
        pose = read(folder / f"{k}-30.jsonl")
        assert row["video_sha256"] == pose["video_sha256"]
        if not Path(k + ".tile").exists():
            if tiles is None:
                tiles = load(ROOT / "snufspin-tracker-benchmark/upstream").half().to(memory_format=torch.channels_last)
            detect(tiles, k, row)
        t = np.array(row["frame_times_s"])
        anchor = real(row, dict(truth=[], unknown_s=[], approx_s=[]), pose)[:, :WIDTH].astype("f")
        grid = np.arange(len(anchor)) / RATE
        _, chunks = pack(row["camera"], t, detectors(k, row), bodies(pose,row,t), grid)
        name = "paths-" + k
        store(name, grid, chunks, np.full((len(grid),2), -1,"f"), np.zeros(len(grid),bool), anchor)
        save(name, np.full(len(grid),-1,"f"), np.full(len(grid),np.nan,"f"), activity(pose,grid))
        frames = predict(models,k,timing=policy["timing"])
        peaks = scorer.peaks(frames,0,0.0)
        prior = read(root/"replay"/f"{k}-live.json")
        assert prior["video_sha256"] == row["video_sha256"]
        sealed[k] = dict(video_sha256=row["video_sha256"],live_play=prior["hits_s"],
                         hybrid=[t for t,p in peaks if p >= policy["threshold"]])
    with (root/"sealed"/"predictions.json").open("x") as f:
        json.dump(sealed, f, allow_nan=False, sort_keys=True)

if __name__=="__main__":
    main()
