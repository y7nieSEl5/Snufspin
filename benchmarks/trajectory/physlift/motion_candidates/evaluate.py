"""Compare masked proposal sources using shared weights and training-only thresholds."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from propose import SOURCES, interaction, read
from scipy.ndimage import gaussian_filter1d
from torch import nn

from benchmarks.trajectory.physlift.motion_events import TRAIN, pair, score, valid

ARMS = (*SOURCES, "both")
# Hold related tripod recordings out together, including for normalization.
GROUPS = ({"p2", "p3"}, {"t1", "t2", "t3"}, {"v5"})


def design(z, arm):
    parts, incoming, outgoing = [], [], []
    for src in SOURCES:
        active = arm in (src, "both")
        p, a, b = (z[src + suffix] * active for suffix in ("", "_in", "_out"))
        parts.extend((p, a, b))
        incoming.append(a)
        outgoing.append(b)
    parts.extend(interaction(a, b) for a in incoming for b in outgoing)
    return np.column_stack(parts).astype(np.float32)


def exposures(k):
    with np.load(Path("features") / f"{k}.npz") as data:
        z = {s: data[s] for s in data if not s.endswith(("_win", "_eligible", "_obs"))}
    x = np.stack([design(z, arm) for arm in ARMS])
    return z["ts"], z["frame"], x


def pack(table, keys, refs):
    xx, row, yy = [], [], []
    offset = 0
    for k in sorted(keys):
        ts, frames, x = table[k]
        ref = refs[k]
        keep = np.array([valid(t, ref) for t in ts])
        time = ts[keep]
        dt = abs(time[:, None] - ref["truth"]).min(1)
        target = np.exp(-0.5 * (dt / 0.052) ** 2)
        xx.append(x[:, keep[frames]])
        row.append(offset + np.cumsum(keep)[frames[keep[frames]]] - 1)
        yy.append(target)
        offset += len(time)
    return (
        torch.from_numpy(np.concatenate(xx, axis=1)),
        torch.from_numpy(np.concatenate(row)),
        torch.tensor(np.concatenate(yy), dtype=torch.float32),
    )


def pool(logit, row, size, active):
    # The hitter is latent. Competing people cannot share an incoming/outgoing pair.
    return logit.new_full((len(ARMS), size), -15.0).scatter_reduce(
        1, row.expand(len(ARMS), -1), logit.masked_fill(~active, -15.0), "amax"
    )


def fit(table, train, test, refs, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x, row, target = pack(table, train, refs)
    live = x.abs().sum(-1) > 0
    scale = x.square().mean((0, 1)).sqrt().clamp_min(0.01)
    x = (x / scale).clamp(-12, 12)
    model = nn.Sequential(
        nn.Linear(x.size(-1), 48),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(48, 24),
        nn.SiLU(),
        nn.Linear(24, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(8.0))
    for _ in range(14):
        # Shuffle whole time blocks so each example retains every competing player.
        bounds = torch.arange(0, len(target), 2048)
        cuts = torch.searchsorted(row, torch.cat([bounds, torch.tensor([len(target)])]))
        for j in torch.randperm(len(bounds)):
            sl = slice(cuts[j], cuts[j + 1])
            y = target[bounds[j] : bounds[j] + 2048]
            p = pool(
                model(x[:, sl]).squeeze(-1), row[sl] - bounds[j], len(y), live[:, sl]
            )
            opt.zero_grad()
            loss(p, y.expand_as(p)).backward()
            opt.step()
    model.eval()
    result, people = {}, {}
    with torch.no_grad():
        for k in sorted(test):
            ts, frame, a = table[k]
            z = torch.from_numpy(a)
            logits = model((z / scale).clamp(-12, 12)).squeeze(-1)
            p = pool(logits, torch.from_numpy(frame), len(ts), z.abs().sum(-1) > 0)
            result[k] = p.sigmoid().numpy()
            people[k] = (
                logits.masked_fill(z.abs().sum(-1) == 0, -15.0).sigmoid().numpy()
            )
    return result, people


def train_one(seed):
    table = {k: exposures(k) for k in META["refs"]}
    assert set.union(*GROUPS) == TRAIN and sum(map(len, GROUPS)) == len(TRAIN)
    scores, people = {}, {}
    for test in (*GROUPS, table.keys() - TRAIN):
        calls, persons = fit(table, TRAIN - test, test, META["refs"], seed)
        scores.update(calls)
        people.update(persons)
    np.savez(f"person-{seed}.npz", **people)
    np.savez(f"scores-{seed}.npz", **scores)


def peaks(ts, prob, ref, locked=()):
    # Smooth in time, then suppress neighboring exposures. Do not move existing calls.
    s = gaussian_filter1d(prob.astype(float), 0.032 / np.median(np.diff(ts)))
    blocked = np.array([not valid(t, ref) for t in ts])

    def block(t):
        blocked[ts.searchsorted(t - 0.45, side="right") : ts.searchsorted(t + 0.45)] = (
            True
        )

    for t in locked:
        block(t)
    for i in np.argsort(-s, kind="stable"):
        if not blocked[i] and prob[i] > 1e-6:
            block(ts[i])
            yield (float(s[i]), float(ts[i]))


def ranked(keys, ts, pred, refs, lock):
    return sorted(
        (
            (s, k, t)
            for k in sorted(keys)
            for s, t in peaks(ts[k], pred[k], refs[k], lock.get(k, []))
        ),
        reverse=True,
    )


def calibrate(truth, standalone, additions, live):
    # With 450 ms NMS, distinct peaks cannot match the same mark at 100 ms.
    total = sum(map(len, truth.values()))
    best, hit, cut = 0.0, 0, 1.0
    for i, (s, k, t) in enumerate(standalone, 1):
        hit += bool(pair(truth[k], [t]))
        f1 = 2 * hit / (total + i)
        if f1 > best and (i == len(standalone) or standalone[i][0] < s):
            best, cut = f1, s
    missed = {k: set(y) - pair(y, live[k]) for k, y in truth.items()}
    bad = max((s for s, k, t in additions if not pair(missed[k], [t])), default=0.0)
    return cut, bad


def events(keys, ranked_rows, locked=None):
    calls = {k: list(locked[k]) if locked else [] for k in keys}
    for _, k, t in ranked_rows:
        calls[k].append(t)
    return {k: sorted(v) for k, v in calls.items()}


def metrics(truth, calls, baseline, minutes):
    counts, matches = score(truth, calls)
    return dict(
        **counts,
        gain=sorted(matches - baseline),
        lost=sorted(baseline - matches),
        extras_per_min=counts["extra"] / minutes,
    )


def evaluate(meta, probs, truth_override=None):
    refs = meta["refs"]
    ts = {k: np.load(f"features/{k}.npz")["ts"] for k in refs}
    keys = sorted(refs.keys() - TRAIN)
    truth = {
        k: (truth_override[k] if truth_override else refs[k]["truth"]) for k in keys
    }
    train = {k: refs[k]["truth"] for k in TRAIN}
    live = {
        k: [t for t in meta["calls"][k]["live"] if valid(t, ref)]
        for k, ref in refs.items()
    }
    minutes = (
        sum(
            np.diff(ts[k])[np.array([valid(t, refs[k]) for t in ts[k][:-1]])].sum()
            for k in keys
        )
        / 60
    )
    base, matched = score(truth, {k: live[k] for k in keys})
    out = {
        "minutes": minutes,
        "live": dict(**base, extras_per_min=base["extra"] / minutes),
    }
    misses = {k: set(y) - pair(y, live[k]) for k, y in truth.items()}
    for i, arm in enumerate(ARMS):
        pred = {k: p[i] for k, p in probs.items()}
        cut, high = calibrate(
            train,
            ranked(TRAIN, ts, pred, refs, {}),
            ranked(TRAIN, ts, pred, refs, live),
            live,
        )
        candidates = ranked(keys, ts, pred, refs, {})
        adds = ranked(keys, ts, pred, refs, live)
        proposals = {
            "standalone": events(keys, [r for r in candidates if r[0] >= cut]),
            "equal": events(keys, candidates[: base["calls"]]),
            "augment": events(keys, [r for r in adds if r[0] > high], live),
        }
        changes = {
            name: metrics(truth, v, matched, minutes) for name, v in proposals.items()
        }
        helpful = [
            (rank, k, t, s)
            for rank, (s, k, t) in enumerate(adds, 1)
            if pair(misses[k], [t])
        ]
        out[arm] = dict(
            cut=cut,
            high=high,
            **changes,
            helpful=helpful,
            top_adds=adds[:20],
            accepted=[r for r in adds if r[0] > high],
            calls=proposals,
        )
    return out


if __name__ == "__main__":
    META = read(Path("data/meta.json"))
    if sys.argv[1] == "fit":
        train_one(int(sys.argv[2]))
    else:
        files = [np.load(f"scores-{s}.npz") for s in sys.argv[2:]]
        mean = {k: np.mean([f[k] for f in files], 0) for k in META["refs"]}
        out = evaluate(META, mean)
        Path("results.json").write_text(json.dumps(out, indent=2))
        for a in ARMS:
            print(
                a,
                [
                    (n, out[a][n]["matches"], out[a][n]["extra"], out[a][n]["tight"])
                    for n in ("standalone", "equal", "augment")
                ],
                out[a]["helpful"][:3],
            )
