"""Regularized candidate classifier. All transforms fit only on training recordings."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def visual_features(embeddings, valid):
    """Pool appearance and ordered changes around contact for each crop."""
    x = embeddings.astype(float)
    x /= np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    pre, mid, post = x[:, :3].mean(1), x[:, 3], x[:, 4:].mean(1)
    motion = np.linalg.norm(np.diff(x, axis=1), axis=-1)
    features = np.column_stack(
        [a.reshape(len(x), -1) for a in (mid, mid - pre, post - mid, motion)]
    )
    features[~valid] = 0
    return features


def design(record, blocks):
    score = logit(np.clip(record["score"], 0.0001, 0.9999))
    return np.column_stack([score] + [record[name] for name in blocks])


def labels(record):
    # At most one positive per reference. Prefer the closest candidate in
    # overlapping tolerance windows, never a second positive for one hit.
    distance = abs(record["times"][:, None] - np.asarray(record["truth"])[None, :])
    i, j = np.where(distance <= 0.1 + 1e-9)
    y = np.zeros(len(record["times"]))
    used = set()
    for idx in np.argsort(distance[i, j]):
        if not y[i[idx]] and j[idx] not in used:
            y[i[idx]] = 1
            used.add(j[idx])
    return y


def train(records, blocks):
    x = np.vstack([design(d, blocks) for d in records])
    y = np.concatenate([labels(d) for d in records])
    center = x.mean(0)
    scale = x.std(0).clip(0.15)
    if "rgb" in blocks:
        # Control total RGB regularization independently of embedding width.
        width = records[0]["rgb"].shape[1]
        assert blocks[-1] == "rgb"
        scale[-width:] = np.linalg.norm(x[:, -width:].std(0)).clip(0.01) / 3
    x = np.column_stack([np.ones(len(y)), (x - center) / scale])

    def objective(w):
        z = x @ w
        penalty = w.copy()
        penalty[0] = 0
        return np.logaddexp(0, z).sum() - y @ z + penalty @ w, x.T @ (
            expit(z) - y
        ) + 2 * penalty

    res = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not res.success:
        raise RuntimeError(res.message)
    return {
        "center": center,
        "scale": scale,
        "weight": res.x,
        "blocks": np.array(blocks, dtype=str),
    }


def predict(model, record):
    x = design(record, model["blocks"])
    return expit(
        (x - model["center"]) / model["scale"] @ model["weight"][1:]
        + model["weight"][0]
    )
