"""Fit matched three-way spin heads on AD, then score frozen policies on AD and ACE."""
import argparse
from collections import Counter
from pathlib import Path
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

ARMS = ("incoming", "both", "fitted")
CLASSES = ["backspin", "flat", "topspin"]


def read_index(path):
    rows = {}
    with path.open() as stream:
        for row in map(json.loads, stream):
            key = row["id"]
            if key in rows:
                raise ValueError(f"duplicate ID {key} in {path}")
            rows[key] = row
    return rows


def load(root, split):
    labels = read_index(root / f"{split}-labels.jsonl")
    features = read_index(root / f"{split}-features.jsonl")
    if labels.keys() != features.keys():
        raise ValueError(f"{split} feature and label IDs differ")
    rows = []
    for key, label in labels.items():
        f = features[key]["features"]
        x = []
        if f:
            x.append(f["incoming"])
            if f["rebound"] is not None:
                x.append(x[-1] + f["rebound"])
                if f["velocities"] is not None:
                    x.append(x[-1] + f["velocities"])
        rows.append((label["group"], label["category"], x, bool(f and f["speed_supported"])))
    return rows


def fit(rows, arm, penalty):
    selected = [(g, y, x[arm]) for g, y, x, _ in rows if len(x) > arm]
    groups, y, x = zip(*selected)
    y, x = np.array(y), np.array(x)
    # Equal total weight per physical shot within each class, then per class.
    by_group = Counter(groups)
    w = np.array([1 / by_group[g] for g in groups])
    totals = np.bincount(y, weights=w, minlength=3)
    if min(totals) == 0:
        raise ValueError("missing training class")
    w /= 3 * totals[y]
    mean = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w))
    scale[scale < 1e-8] = 1
    x = np.column_stack(((x - mean) / scale, np.ones(len(x))))
    truth = np.eye(3)[y]

    def objective(params):
        theta = params.reshape(x.shape[1], 3)
        logits = x @ theta
        logp = logits - logsumexp(logits, axis=1, keepdims=True)
        loss = -np.dot(w, logp[np.arange(len(y)), y]) + penalty / 2 * (theta[:-1] ** 2).sum()
        grad = x.T @ (w[:, None] * (np.exp(logp) - truth))
        grad[:-1] += penalty * theta[:-1]
        return loss, grad.ravel()

    result = minimize(objective, np.zeros(x.shape[1] * 3), method="L-BFGS-B", jac=True,
                      options={"maxiter": 500, "ftol": 1e-10})
    if not result.success:
        raise RuntimeError(result.message)
    theta = result.x.reshape(-1, 3)
    return dict(mean=mean.tolist(), scale=scale.tolist(), weights=theta[:-1].T.tolist(),
                bias=theta[-1].tolist())


def confusion(rows, heads, arm, strict=False):
    matrices = {}
    routes = Counter()
    for group, y, vectors, speed_supported in rows:
        if not vectors:
            routes["unresolved"] += 1
            continue
        level = min(arm, len(vectors) - 1)
        if strict and level == 2 and not speed_supported:
            level = 1
        routes[ARMS[level]] += 1
        mean, scale, weights, bias = heads[level]
        best = np.argmax(weights @ ((vectors[level] - mean) / scale) + bias)
        matrices.setdefault(group, np.zeros((3, 3), dtype=int))[y, best] += 1
    return matrices, routes


def stats(cm, classes):
    # Also accepts a stack of bootstrap confusion matrices.
    true, pred = cm.sum(-1), cm.sum(-2)
    tp = cm.diagonal(axis1=-2, axis2=-1)
    denom = (true + pred)[..., classes]
    num = 2 * tp[..., classes]
    f1 = np.divide(num, denom, out=np.zeros_like(num, dtype=float), where=denom > 0)
    return f1.mean(-1), tp.sum(-1) / cm.sum(axis=(-2, -1))


def arrays(head):
    return tuple(np.asarray(head[k]) for k in ("mean", "scale", "weights", "bias"))


def report(rows, heads, classes):
    if not any(x for _, _, x, _ in rows):
        return {"views": len(rows), "resolved": 0}
    scores, by_arm = {}, []
    for arm, name in enumerate(ARMS):
        matrices, routes = confusion(rows, heads, arm)
        stack = np.stack([matrices[k] for k in sorted(matrices)])
        by_arm.append(stack)
        cm = stack.sum(0)
        f1, acc = stats(cm, classes)
        scores[name] = dict(accuracy=acc, macro_f1=f1, confusion=cm.tolist(), routes=dict(routes))
    # Resample the same physical shots (AD) or games (ACE) for both policies.
    rng = np.random.default_rng(806)
    n = len(stack)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=2000)
    intervals = {}
    boot = [stats(np.tensordot(weights, m, axes=1), classes)[0] for m in by_arm]
    for a, b in ((1, 0), (2, 1), (2, 0)):
        intervals[f"{ARMS[a]}_minus_{ARMS[b]}"] = np.quantile(boot[a] - boot[b], [.025, .975]).tolist()
    gated, routes = confusion(rows, heads, 2, strict=True)
    cm = sum(gated.values())
    return dict(views=len(rows), resolved=int(cm.sum()), resolved_groups=n,
                arms=scores, paired_macro_f1_delta_ci95=intervals,
                velocity_only_with_supported_speed=dict(macro_f1=stats(cm, classes)[0], routes=dict(routes)))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = {s: load(args.data, s) for s in ("train", "validation", "test", "ace", "ace-auto")}
    groups = [{g for g, *_ in data[s]} for s in ("train", "validation", "test")]
    if any(a & b for i, a in enumerate(groups) for b in groups[i+1:]):
        raise ValueError("AD physical shot appears in multiple splits")
    model = dict(version=1, classes=CLASSES)
    selection, heads = {}, []
    for i, name in enumerate(ARMS):
        best = -np.inf
        for lam in (.001, .01, .1):
            head = fit(data["train"], i, lam)
            matrices, _ = confusion(data["validation"], heads + [arrays(head)], i)
            f1 = stats(sum(matrices.values()), [0, 1, 2])[0]
            if f1 > best:
                model[name] = head
                selection[name] = dict(l2=lam, macro_f1=f1)
                best = f1
        heads.append(arrays(model[name]))
    model["preferred"] = max(ARMS, key=lambda k: selection[k]["macro_f1"])
    results = {"validation_selection": selection, "preferred": model["preferred"], "splits": {}}
    for split, rows in data.items():
        results["splits"][split] = dict(views=len(rows), groups=len({r[0] for r in rows}),
                                         labels=np.bincount([r[1] for r in rows], minlength=3).tolist())
    for split, classes in (("validation", [0, 1, 2]), ("test", [0, 1, 2]), ("ace", [0, 2]), ("ace-auto", [0, 2])):
        rows = data[split]
        results[split] = {"all": report(rows, heads, classes),
                          "shared_fit": report([r for r in rows if len(r[2]) == 3], heads, classes)}
    # Isolate information gain when every head sees identical training and test views.
    complete = [r for r in data["train"] if len(r[2]) == 3]
    controlled = [arrays(fit(complete, i, selection[name]["l2"])) for i, name in enumerate(ARMS)]
    results["matched_training"] = {
        "train_views": len(complete),
        "test": report([r for r in data["test"] if len(r[2]) == 3], controlled, [0, 1, 2]),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "heads.json", model)
    write(args.output / "results.json", results)


if __name__ == "__main__":
    main()
