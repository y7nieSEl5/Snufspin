"""Offline cut audit against original independent masks. No parameter fitting."""

import argparse
import json
from pathlib import Path

import torch

from activity_model import HZ, load_checkpoint, predict, propose
from annotate import blind_batch
from feedback import sources
from frame_score import reference
from retention import complement, evaluate, overlap
from review_audit import labels_for
from score import index, read_rows
from tripod_score import score as verify_tripod


def suites(root):
    tripod = root / "tripod/batch"
    session = json.loads((root / "tripod/review-312/session.json").read_text())
    verify_tripod(tripod, session)
    clips, _ = blind_batch(tripod / "tripod")
    labels = labels_for(clips, session, {"revision": 312, "initial": {}, "exclude_frames": {}})
    yield "tripod", tripod / "reference", labels, tripod / "guarded.jsonl", ("p2", "p3")
    val = root / "validation"
    masks = index(read_rows(val / "audit-final/masks.jsonl"))
    yield "validation", val / "reference", masks, val / "audit-final/guarded.jsonl", ("v4", "v5")
    labels = {}
    for source in sources.values():
        for r in read_rows(source):
            times = r["frame_times_s"]
            end = 2 * times[-1] - times[-2]
            dead = [[a, min(b, end)] for a, b in r["downtime_s"]]
            labels[r["id"]] = {
                "interval_s": [0, end],
                "live_s": list(complement(dead, end)),
                "downtime_s": dead,
                "unknown_s": [],
                "hits_s": reference(r, "hit"),
                "approx_s": [
                    e["time_s"] for e in r["events"] if "uncertain_s" in e and e["kind"] == "hit"
                ],
                "video_sha256": r["video_sha256"],
            }
    yield "historical", val / "regression/original", labels, None, tuple(labels)


def compare(rows, truth, keys):
    pred = {k: rows[k] for k in keys}
    labels = {k: truth[k] for k in keys}
    results = evaluate(pred, labels)
    total = results["total"]
    # Evaluate activity before padding too. Weight by elapsed time and
    # exclude unknown spans. Only original live/downtime intervals count.
    live = dead = 0.0
    for k in keys:
        for i, p in enumerate(rows[k]["live"]):
            t = (i / HZ, min((i + 1) / HZ, rows[k]["duration_s"]))
            if p >= 0.5:
                live += overlap(t, labels[k]["live_s"])
            else:
                dead += overlap(t, labels[k]["downtime_s"])
    return {
        "total": total,
        "active": results["active_clips"],
        "raw_live": live / total["live_s"] if total["live_s"] else None,
        "raw_dead": dead / total["dead_s"] if total["dead_s"] else None,
    }


def benchmark(folder, output):
    output.mkdir()
    models = {p.stem: load_checkpoint(p) for p in sorted(folder.glob("*.pt"))}
    if not models:
        raise ValueError("No checkpoints")
    results = {k: {} for k in models}
    for suite, base, labels, guard, keys in suites(Path("..")):
        tracks = index(read_rows(base / "tracks.jsonl"))
        calls = index(read_rows(base / "combined/detected/events.jsonl"))
        path = base / "combined/v5b-real/B" if guard else Path("../feedback/v5b-real/B")
        frames = index(read_rows(path / "frames.jsonl"))
        guards = index(read_rows(guard)) if guard else {}
        if not (tracks.keys() == labels.keys() == calls.keys() == frames.keys()):
            raise ValueError("Mismatched tracks, scores or references")
        for name, model in models.items():
            rows = {}
            for k, track in tracks.items():
                if guard and guards[k]["video_sha256"] != track["video_sha256"]:
                    raise ValueError("Video integrity source differs")
                pred = predict(model, track, frames[k])
                rows[k] = propose(pred, calls[k], guards[k]["stalled_s"] if guard else [])
            with (output / f"{suite}-{name}.jsonl").open("x") as out:
                for row in rows.values():
                    print(json.dumps(row, allow_nan=False), file=out)
            report = compare(rows, labels, keys)
            report["multiball_cut_s"] = sum(
                b - a for k in ("p1", "v3") if k in rows for a, b in rows[k]["remove_s"]
            )
            if suite == "validation":
                report["idle"] = compare(rows, labels, ("v1", "v2"))["total"]
            results[name][suite] = report
            s = report["total"]
            print(
                suite,
                name,
                *(
                    round(v, 4)
                    for v in (
                        report["raw_live"],
                        report["raw_dead"],
                        s["live_retained"],
                        s["dead_removed"],
                        s["removed_live_s"],
                        s["removed_hits"],
                        s["whole_lost"],
                        s["split"],
                        s["endpoints"] - s["retained_endpoints"],
                        report["multiball_cut_s"],
                    )
                ),
            )
    (output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(2)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    benchmark(args.folder, args.output)
