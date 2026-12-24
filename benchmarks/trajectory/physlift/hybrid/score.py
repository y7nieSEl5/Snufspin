"""Frozen evaluation. Ranked FP budgets are descriptive, never inference thresholds."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from train import GROUPS, keys


def peaks(t, p):
    candidates = find_peaks(np.r_[-1, p, -1])[0] - 1
    chosen = []
    blocked = np.zeros(len(t), bool)
    for i in sorted(candidates, key=lambda i: -p[i]):
        if not blocked[i]:
            chosen.append(i)
            blocked[t.searchsorted(t[i] - 0.25) : t.searchsorted(t[i] + 0.25, "right")] = True
    return np.array(chosen, dtype=int)


def matches(hits, calls):
    # Earliest feasible pairing maximizes cardinality under a common time tolerance.
    j = 0
    found = []
    calls = sorted(calls)
    for u in sorted(hits):
        while j < len(calls) and calls[j] < u - 0.1:
            j += 1
        if j < len(calls) and calls[j] <= u + 0.1:
            found.append(u)
            j += 1
    return found


def metrics(tp, n, total):
    return dict(
        tp=tp,
        extra=n - tp,
        hits=total,
        precision=round(tp / max(1, n), 4),
        recall=round(tp / total, 4),
        f1=round(2 * tp / (total + n), 4),
    )


def budget(truth, ranked, limit):
    calls = {k: [] for k in truth}
    tp = 0
    for n, (_, k, u) in enumerate(sorted(ranked, reverse=True), 1):
        before = len(matches(truth[k], calls[k]))
        calls[k].append(u)
        new = tp + len(matches(truth[k], calls[k])) - before
        if n - new > limit:
            break
        tp = new
    return tp


def clicks():
    counts = Counter()
    for key in keys("click-*"):
        r = np.load(key + ".npz")
        counts.update(
            visible=int(r["visible"].sum()),
            observed=int(r["observed"].sum()),
            retained=int(r["good"].any(1).sum()),
        )
        sides = 0
        for sign in [-1, 1]:
            mask = r["side"] * sign > 0
            good = Counter(r["tracks"][mask][r["good"][mask]])
            all_ids = Counter(r["tracks"][mask].flatten())
            sides += any(v >= 3 and 2 * v >= all_ids[j] for j, v in good.items())
        counts["sides" + str(sides)] += 1
    return dict(counts)


def score(arm, groups=GROUPS):
    truth, ranked, sessions = {}, [], {}
    assoc = Counter()
    total = Counter()
    ms = frames = 0
    off_count = seconds = 0
    matched = {}
    for group in groups:
        root = Path(arm) / group
        tp = n = marks = 0
        for path in sorted(root.glob("??.npz")):
            k = path.stem
            r = np.load(path.name)
            pred = np.load(path)
            t, p = r["t"], pred["events"][:, 0]
            ms += float(pred["ms"])
            frames += len(t)
            ix = peaks(t, p)
            ix = ix[r["y"][ix, 0] >= 0]
            truth[k] = r["hits"]
            ranked.extend((float(p[j]), k, t[j]) for j in ix)
            calls = t[ix[p[ix] >= 0.5]]
            matched[k] = matches(truth[k], calls)
            tp += len(matched[k])
            n += len(calls)
            marks += len(truth[k])
        sessions[group] = metrics(tp, n, marks)
        total.update(tp=tp, n=n, marks=marks)
        for path in root.glob("off-*.npz"):
            t = np.load(path.name)["t"]
            p = np.load(path)["events"][:, 0]
            off_count += int((p[peaks(t, p)] >= 0.5).sum())
            seconds += t[-1] - t[0]
        for path in root.glob("click-*.npz"):
            r = np.load(path.name)
            good = r["good"]
            choice = np.load(path)["association"].argmax(1)
            assoc["correct"] += int(
                np.pad(good, ((0, 0), (0, 1)))[np.arange(len(choice)), choice].sum()
            )
            k, event = path.stem[6:].split("-", 1)
            sides = sum(any(r["observed"][r["side"] * s > 0]) for s in (-1, 1))
            kind = "visible" if any(r["visible"] & (r["side"] == 0)) else "hidden"
            found = any(abs(u - float(event)) < 0.002 for u in matched[k])
            for tag in (kind, str(sides) + "sided"):
                assoc[tag] += 1
                assoc[tag + "_hit"] += int(found)
    result = metrics(total["tp"], total["n"], total["marks"])
    result.update(
        groups=sessions,
        at20=budget(truth, ranked, 20),
        ms_per_frame=round(ms / frames, 4),
        review=assoc,
        inactive_s=round(seconds / len(groups), 2),
        fp_min=round(off_count * 60 / seconds, 3) if seconds else None,
    )
    return result


if __name__ == "__main__":
    results = {"oracle": clicks()}
    for arm in "ABCDEFG":
        results[arm] = score(arm)
        assert results[arm]["hits"] == 690
    results["scaling"] = {
        p.name: score(p.name, ["e"]) for p in sorted(Path().glob("E?*")) if p.is_dir()
    }
    print(json.dumps(results, indent=2))
