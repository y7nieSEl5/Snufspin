"""Binary linear-chain CRF over consecutive candidates, reset at long gaps."""

import numpy as np
from contact_verifier import labels
from scipy.optimize import minimize
from scipy.special import expit, logit


def edges(times, players):
    sides = np.array(
        [np.sign(p[3] - 11.885) if p and p[3] is not None else 0 for p in players]
    )
    dt = np.diff(times)
    relation = sides[1:] * sides[:-1]
    return (
        np.column_stack(
            [dt < 0.45, (dt >= 0.45) & (dt <= 2), relation == -1, relation == 1]
        )
        * (dt <= 2)[:, None]
    )


def messages(z, pair):
    # Log odds for prefixes, then exact single and adjacent posterior marginals.
    forward = z.copy()
    for i, w in enumerate(pair):
        forward[i + 1] += np.logaddexp(0, forward[i] + w) - np.logaddexp(0, forward[i])
    prob = expit(forward)
    both = np.empty_like(pair)
    for i in reversed(range(len(pair))):
        both[i] = prob[i + 1] * expit(forward[i] + pair[i])
        prob[i] = both[i] + (1 - prob[i + 1]) * expit(forward[i])
    return prob, both, np.logaddexp(0, forward).sum()


def features(d):
    return np.column_stack(
        [np.ones(len(d["times"])), logit(d["score"].clip(0.0001, 0.9999))]
    )


def train_chain(records):
    x = np.vstack([features(d) for d in records])
    y = np.concatenate([labels(d) for d in records])
    # Zero interactions across recording boundaries.
    edge = np.vstack(
        [np.vstack([d["edges"], np.zeros(d["edges"].shape[1])]) for d in records]
    )[:-1]

    def objective(w):
        z = x @ w[:2]
        pair = edge @ w[2:]
        p, b, partition = messages(z, pair)
        yy = y[:-1] * y[1:]
        cost = partition - y @ z - yy @ pair + w[2:] @ w[2:]
        return cost, np.r_[x.T @ (p - y), edge.T @ (b - yy) + 2 * w[2:]]

    fit = minimize(objective, np.zeros(2 + edge.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return {"chain": fit.x}


def predict_chain(model, record):
    w = model["chain"]
    return messages(features(record) @ w[:2], record["edges"][:, : len(w) - 2] @ w[2:])[
        0
    ]
