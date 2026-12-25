"""Summarize onset contrasts and paired timing on the frozen candidates."""

import numpy as np
from contact_replay import match


def auc(pos, neg):
    if not pos or not neg:
        return None
    delta = np.array(pos)[:, None] - neg
    return float(np.mean((delta > 0) + 0.5 * (delta == 0)))


def separation(events):
    rows = []
    for a, b in [
        ("matched", "1"),
        ("tp", "1"),
        ("miss", "1"),
        ("tp", "extra"),
        ("weak_hit", "weak_other"),
        ("matched", "2"),
    ]:
        for mode in ["raw", "fixed", "two_fixed", "delay", "delay_subset", "aligned"]:
            sets = [
                [r for r in events if r["group"] == group and r.get(mode) is not None]
                for group in (a, b)
            ]
            pos, neg = sets
            same = [
                (p[mode], n[mode]) for p in pos for n in neg if p["key"] == n["key"]
            ]
            rows.append(
                {
                    "positive": a,
                    "negative": b,
                    "mode": mode,
                    "npos": len(pos),
                    "nneg": len(neg),
                    "auc": auc([r[mode] for r in pos], [r[mode] for r in neg]),
                    "pairs": len(same),
                    "within_clip": float(
                        np.mean([(p > n) + 0.5 * (p == n) for p, n in same])
                    )
                    if same
                    else None,
                }
            )
    return rows


def compare(truth, peaks, corrected, duration):
    rows = []
    for arm in ["visual", "retime", "promote", "lower_cutoff"]:
        calls = []
        changed = 0
        for (t, p), u in zip(peaks, corrected, strict=True):
            usable = np.isfinite(u) and 0 <= u <= duration
            if p >= 0.86:
                adjust = arm == "retime" and usable
                calls.append(float(u) if adjust else t)
                changed += int(adjust)
            elif p >= 0.70 and ((arm == "promote" and usable) or arm == "lower_cutoff"):
                calls.append(t)
                changed += 1
        pairs = match(truth, calls)
        rows.append(
            {
                "arm": arm,
                "changed": changed,
                "calls": len(calls),
                "hits": len(pairs),
                "extras": len(calls) - len(pairs),
                "refs": len(truth),
                "within10": len(match(truth, calls, 0.01)),
                "within20": len(match(truth, calls, 0.02)),
                "within35": len(match(truth, calls, 0.035)),
                "within50": len(match(truth, calls, 0.05)),
            }
        )
    return rows


def summary(events, clips, results):
    groups = {}
    for g in sorted({r["group"] for r in events}):
        group = [r for r in events if r["group"] == g]
        ranks = [r["delay_rank"] for r in group if "delay_rank" in r]
        groups[g] = {
            "strong": sum(int(r.get("delay", 0) >= np.log1p(10)) for r in group),
            "total": len(group),
            "available": len(ranks),
            "valid": sum(r["valid"] for r in group),
            "vs_shift": float(np.mean(ranks)) if ranks else None,
        }
    arms = {}
    for arm in ["visual", "retime", "promote", "lower_cutoff"]:
        rows = [r for r in results if r["arm"] == arm]
        counts = {
            k: sum(r[k] for r in rows) for k in rows[0] if k not in ("key", "arm")
        }
        counts["f1"] = 2 * counts["hits"] / (counts["calls"] + counts["refs"])
        arms[arm] = counts
    return {
        "clips": len(clips),
        "valid": [r["key"] for r in clips if r["valid"]],
        "groups": groups,
        "arms": arms,
    }
