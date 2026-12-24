"""Motion-only domain probe and a detector support audit on all reviewed training hits."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from data import TAG, read, rows
from proposals import K


def tracklets(path):
    with np.load(path) as r:
        # Match stereo cadence and restrict to positive, nontrivial tracks.
        if np.median(np.diff(r["t"])) > 0.02:
            return []
        i = np.flatnonzero((r["identity"] >= 0) & (r["identity"] < K))
        k = r["identity"][i]
        ids = r["tracks"][i, k]
        x = r["x"][i, k]
        features = []
        for tid in np.unique(ids):
            z = x[ids == tid]
            if len(z) >= 5:
                # No mass, source, pose, absolute rays or camera identifiers.
                v = np.c_[
                    np.linalg.norm(z[:, 4:7], axis=1),
                    np.linalg.norm(z[:, 7:10], axis=1),
                    z[:, 10:14],
                ]
                features.append(np.r_[v.mean(0), v.std(0)])
        return features


def probe(source):
    def matrix(prefix, test):
        feats = []
        for path in sorted(Path().glob(prefix + "-*.npz")):
            reserved = (
                "mar09" in path.name if prefix == "st" else int(path.stem.split("-")[1]) >= 300
            )
            if reserved == test:
                feats.extend(tracklets(path))
        return np.array(feats)

    def samples(test):
        a, b = matrix(source, test), matrix("st", test)
        return np.vstack((a, b)), np.repeat([0.0, 1.0], [len(a), len(b)])

    x, y = samples(False)
    z, t = samples(True)
    mean, std = x.mean(0), x.std(0).clip(0.0001)
    x, z = [(m - mean) / std for m in (x, z)]
    weights = 0.5 / np.where(y, y.sum(), len(y) - y.sum())

    def loss(w):
        logits = x @ w
        return (
            weights @ (np.logaddexp(0, logits) - y * logits) + 0.005 * w @ w,
            x.T @ (weights * (expit(logits) - y)) + 0.01 * w,
        )

    result = minimize(loss, np.zeros(x.shape[1]), jac=True)
    assert result.success
    n = t.sum()
    auc = (rankdata(z @ result.x)[t == 1].sum() - n * (n + 1) / 2) / (n * (len(t) - n))
    return dict(
        train=[len(y) - int(y.sum()), int(y.sum())],
        test=[len(t) - int(n), int(n)],
        auc=round(auc, 4),
    )


def coverage():
    # Candidate presence is an upper bound on active-ball coverage, not an identity label.
    result = []
    for r in rows(TAG / "abcd/reviewed-final/train.jsonl"):
        t = np.array(r["frame_times_s"])
        raw = read(Path(r["id"] + ".json"))
        present = np.array([bool(f) for f in raw["blobs"][: len(t)]])
        for event in r["events"]:
            if event["kind"] != "hit" or event.get("uncertain_s") is not None:
                continue
            delta = abs(t - event["time_s"])
            result.append(
                [
                    present[delta.argmin()],
                    present[delta <= 0.06].mean(),
                    present[(delta > 0.15) & (delta <= 0.3)].mean(),
                ]
            )
    return dict(hits=len(result), any_component=np.mean(result, 0).round(4).tolist())


if __name__ == "__main__":
    print(json.dumps(dict(base=probe("base"), mix=probe("mix"), coverage=coverage()), indent=2))
