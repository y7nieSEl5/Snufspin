"""Replay the two frozen activity models and edit guards on alternate ball tracks."""

import argparse
import json
from pathlib import Path

from activity_decode import decode
from activity_eval import compare, suites
from impact_peaks import DEST
from joint_eval import evaluate, models_for
from joint_frames import predict
from quiet_intervals import load, quiet_core
from score import index, read_rows


def audit(folder):
    models = models_for("base", (801, 802))
    results = {}
    for suite, base, labels, guard, keys in suites(Path("..")):
        raw, first = load(base)
        other, second = load(
            base.parent / (("link" if suite == "tripod" else "1-link") if guard else "linked")
        )
        guards = index(read_rows(guard)) if guard else {}
        frozen = index(
            read_rows(
                (base / "combined" if guard else Path("../feedback")) / "v5b-real/B/frames.jsonl"
            )
        )
        paths = {"original": {}}
        quiet = {}
        for key in keys:
            r = raw[key]
            if r["video_sha256"] != labels[key]["video_sha256"] or (
                guard and guards[key]["video_sha256"] != r["video_sha256"]
            ):
                raise ValueError("Wrong source")
            stalls = guards[key]["stalled_s"] if guard else []
            quiet[key] = dict(
                quiet_core(r, other[key], first[key], second[key], stalls), stalled_s=stalls
            )
            paths["original"][key] = r
            for row in read_rows(folder / f"{key}.jsonl"):
                source, arm = row["id"].split("-", 1)
                if (
                    source != key
                    or row["video_sha256"] != r["video_sha256"]
                    or row["frame_times_s"] != r["frame_times_s"]
                ):
                    raise ValueError("Alternate track mismatch")
                paths.setdefault(arm, {})[key] = dict(row, id=key)
        group = {}
        for arm, tracks in paths.items():
            frames = {}
            plans = {}
            for k, row in tracks.items():
                frames[k], pred = predict(models, row)
                plans[k] = decode(
                    row,
                    frozen[k],
                    {"id": k, "hits": first[k][0]},
                    pred,
                    quiet[k],
                    "guarded",
                    other[k],
                )
            scores = evaluate(frames, labels, tracks)
            active = compare(plans, labels, keys)["active"]
            group[arm] = {k: scores[k] for k in ("matched", "calls", "total", "f1", "ap")}
            for k in ("dead_removed", "removed_live_s", "removed_hits"):
                group[arm][k] = active[k]
            print(
                suite,
                arm,
                scores["matched"],
                scores["calls"],
                round(scores["f1"], 3),
                round(active["dead_removed"], 3),
                round(active["removed_live_s"], 3),
                flush=True,
            )
        results[suite] = group
    (folder / "activity.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    audit(DEST / p.parse_args().folder)
