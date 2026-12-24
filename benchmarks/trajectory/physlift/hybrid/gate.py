"""Use the archived review revision, suppression, AP and one-to-one matching unchanged."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from data import LIVE, TAG, read
from features import RATE, WIDTH
from path_net import AnchoredPathNet, PathNet


@torch.no_grad()
def predict(models, key):
    x = torch.tensor(np.load(key + ".npy")[:, :WIDTH], device="cuda").float()[None]
    p = torch.stack([net(x).sigmoid()[0] for net in models]).mean(0)
    return dict(frame_times_s=(np.arange(len(p)) / RATE).tolist(), probabilities=p.tolist())


def main(prefix="gate", predict=predict, factory=PathNet):
    # Import the historical scorer before any module with the same basename.
    sys.path.insert(0, str(TAG / "activity-v6/benchmarks/trajectory/rally-tagger"))
    sys.path.insert(1, str(TAG / "activity-v6"))
    from joint_eval import evaluate, index, read_rows, suites

    refs = read(LIVE / "meta.json")["refs"]
    models = []
    for seed in (801, 802):
        weights = torch.load(f"{prefix}-{seed}.pt", weights_only=True)
        if factory is AnchoredPathNet:
            model = factory.from_checkpoint(weights)
        else:
            model = factory()
            model.load_state_dict(weights)
        model = model.cuda().eval()
        models.append(model)
    dev = {k: predict(models, k) for k in ("t1", "t2", "t3")}
    dev_labels = {k: dict(refs[k], hits_s=refs[k]["truth"]) for k in dev}
    empty = {k: dict(samples=[]) for k in dev}

    def evaluate_dev(th):
        return evaluate(dev, dev_labels, empty, th)["f1"]

    threshold = max([i / 100 for i in range(5, 100)], key=evaluate_dev)
    print("calibration", threshold, evaluate_dev(threshold), flush=True)
    _, base, labels, _, keys = next(suites(TAG))
    tracks = index(read_rows(base / "tracks.jsonl"))
    frozen = index(read_rows(base / "combined/v5b-real/B/frames.jsonl"))
    ref = evaluate({k: frozen[k] for k in keys}, labels, tracks)
    assert (ref["matched"], ref["calls"], ref["total"]) == (94, 114, 105)
    frames = {k: predict(models, k) for k in keys}
    calibrated = evaluate(frames, labels, tracks, threshold)
    report = dict(
        baseline=ref,
        threshold=threshold,
        calibration_f1=evaluate_dev(threshold),
        fixed=evaluate(frames, labels, tracks, 0.55),
        calibrated=calibrated,
        passed=bool(calibrated["f1"] >= ref["f1"]),
    )
    print(report)
    Path("parity.json" if prefix == "gate" else "multi.json").write_text(
        json.dumps(report, indent=2)
    )
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
