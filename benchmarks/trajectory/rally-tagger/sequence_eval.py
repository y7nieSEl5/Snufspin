"""Leave one development suite out. Replay separately on a complete assisted review."""

import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from contact_sequence import candidates, fit, predict, select, support
from score import index, match_pairs, read_rows
from swing_support import side, swings


def valid(row, t):
    return not any(a <= t < b for a, b in row["unknown_s"]) and all(
        abs(t - u) > 0.1 for u in row["approx_s"]
    )


def train(rows):
    data = []
    for r in rows:
        if r["suite"] not in ("tripod", "validation", "historical"):
            raise ValueError("Unexpected training suite")
        for t, x in r["items"]:
            if valid(r, t):
                data.append((x, int(any(abs(t - u) <= 0.1 for u in r["truth"]))))
    x, y = zip(*data)
    return fit(np.stack(x), np.array(y))


def apply(row, model, report):
    items = row["items"]
    raw = [(t, x[0]) for t, x in items]
    output = predict(items, model)
    row["raw"] = select(raw, 0.55)
    row["wide"] = select(raw, 0.55, 0.55)
    row["context"] = select(output)
    row["context_wide"] = select(output, 0.5, 0.55)
    row["pose"] = row["context"]
    if report:
        row["motion"] = swings(report, row["track"])
        row["pose"] = select(support(output, row["motion"]))


def metrics(rows, name):
    n = m = c = bounce = 0
    for r in rows:
        calls = [t for t, _ in r[name] if valid(r, t)]
        c += len(calls)
        n += len(r["truth"])
        m += len(match_pairs(r["truth"], calls, 0.1))
        bounce += len(match_pairs(r.get("bounces", []), calls, 0.1))
    return {
        "matched": m,
        "calls": c,
        "labels": n,
        "f1": 2 * m / (n + c) if n + c else None,
        "bounce_overlaps": bounce if any(r.get("bounces") for r in rows) else None,
    }


def report(rows):
    groups = {"pooled": rows}
    for r in rows:
        groups.setdefault(r["suite"], []).append(r)
    return {
        s: {
            name: metrics(group, name)
            for name in ("raw", "wide", "context", "context_wide", "pose")
        }
        for s, group in groups.items()
    }


def development(folder):
    with gzip.open(folder / "dev-rev50-176.json.gz") as f:
        dev = json.load(f)
    reports = index(
        r
        for p in ("tripod", "elevated")
        for r in read_rows(folder / "tracks" / (p + "-zoom.jsonl"))
    )
    for r in dev:
        r["items"] = candidates(r["track"], r["frame"])
    for s in sorted({r["suite"] for r in dev}):
        model = train([r for r in dev if r["suite"] != s])
        for r in dev:
            if r["suite"] == s:
                apply(r, model, reports.get(r["key"]))
    return report(dev), train(dev)


def diagnostics(row):
    truth = row["truth"]
    calls = [t for t, _ in row["raw"]]
    pairs = match_pairs(truth, calls, 0.1)
    matches = dict(pairs)
    misses = set(range(len(truth))) - matches.keys()
    unmatched = set(range(len(calls))) - set(matches.values())
    double = [
        i
        for i in misses
        if sum(abs(calls[j] - truth[i]) <= 1.0 for j in unmatched) >= 2
    ]
    revised = [t for t, _ in row["context"]]
    corrected = dict(match_pairs(truth, revised, 0.1))
    output = {
        "unchanged": sum(abs(truth[i] - calls[j]) < 0.0001 for i, j in pairs),
        "labels_within_100ms": sum(b - a <= 0.1 for a, b in itertools.pairwise(truth)),
        "two_unmatched_calls_within_1s": len(double),
        "double_recovered": sum(i in corrected for i in double),
        "gained": len(corrected.keys() - matches.keys()),
        "lost": len(matches.keys() - corrected.keys()),
        "swing_proxy": {},
    }
    for player in ("near", "far", "unknown"):
        ids = [i for i, t in enumerate(truth) if side(row["motion"], t) == player]
        output["swing_proxy"][player] = [sum(i in matches for i in ids), len(ids)]
    return output


def september(folder, model):
    rows = []
    source = (folder / "frozen.json").read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    frozen = json.loads(source)["clips"]
    refs = index(read_rows(folder / "assisted/marks.jsonl"))
    if refs.keys() != frozen.keys() or set(refs) != {"t1", "t2", "t3"}:
        raise ValueError("Incomplete September review")
    for key, ref in refs.items():
        base = folder / "tracks" / key
        track = json.loads((base / "contact-input.jsonl").read_text())
        frame = json.loads((base / "pred/frames.jsonl").read_text())
        if (
            not ref["complete"]
            or ref["assisted"] != digest
            or ref["video_sha256"] != track["video_sha256"]
            or track["id"] != key
        ):
            raise ValueError("Review and track differ")
        if ref["unknown_s"] or ref["approx_s"]:
            raise ValueError("This timing audit requires the fully marked revision")
        row = dict(
            ref,
            truth=ref["hits_s"],
            track=track,
            suite=key,
            items=candidates(track, frame),
        )
        (pose,) = read_rows(folder / "tracks" / (key + "-players.jsonl"))
        apply(row, model, pose)
        if [t for t, _ in row["raw"]] != frozen[key]["arms"]["rev50"]["hits_s"]:
            raise ValueError("Failed frozen call replay")
        rows.append(row)
    return report(rows), {r["suite"]: diagnostics(r) for r in rows}


def export(folder):
    from adapt_score import groups

    base = Path("impact/fusion")
    tracks = index(
        r for r in read_rows(base / "tracks.jsonl") if r["id"].endswith("-rev50")
    )
    frames = index(
        r for r in read_rows(base / "pred/frames.jsonl") if r["id"].endswith("-rev50")
    )
    out = []
    for suite, key, ref, truth, *_ in groups():
        out.append(
            {
                "suite": suite,
                "key": key,
                "track": tracks[key + "-rev50"],
                "frame": frames[key + "-rev50"],
                "truth": truth,
                "unknown_s": ref["unknown_s"],
                "approx_s": ref["approx_s"],
                "bounces": [
                    e["time_s"]
                    for e in ref.get("events", [])
                    if e["kind"] == "bounce" and not e.get("uncertain")
                ],
            }
        )
    with gzip.open(folder / "dev-rev50-176.json.gz", "xt") as f:
        json.dump(out, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--export", action="store_true", help="sc4 development data preparation only"
    )
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.export:
        export(args.folder)
    else:
        if not args.output:
            p.error("Supply --output for replay")
        dev, model = development(args.folder)
        results, audit = september(args.folder, model)
        args.output.mkdir()
        for key, value in [
            ("context-model", model),
            (
                "context-results",
                {"development": dev, "assisted": results, "audit": audit},
            ),
        ]:
            (args.output / (key + ".json")).write_text(
                json.dumps(value, indent=2, allow_nan=False) + "\n"
            )
