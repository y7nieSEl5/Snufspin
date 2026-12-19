"""Run from the staged joint replay. Measure one-to-one gains and losses per clip."""

import argparse
import csv
import itertools
import json
from pathlib import Path

from competitive_hits import compete, evidence, rescan
from joint_direction import load
from joint_paths import read
from lens import Lens
from score import match_pairs
from sequence_eval import valid


def score(ref, calls):
    pred = [t for t in calls if valid(ref, t)]
    truth = ref["truth"]
    pairs = dict(match_pairs(truth, pred, 0.1))
    # A short adjacent pair is a timing diagnostic. There are no reviewed
    # point boundaries here and a video edit may separate the two marks.
    eligible = [
        i
        for i, (x, y) in enumerate(itertools.pairwise(truth))
        if 0.45 <= y - x <= 2.5
        and not any(x <= v <= y for v in ref["approx_s"])
        and not any(a <= y and b > x for a, b in ref["unknown_s"])
    ]
    return {
        "marks": len(truth),
        "pairs": len(eligible),
        "adjacent": sum(
            i in pairs and i + 1 in pairs and pairs[i] + 1 == pairs[i + 1]
            for i in eligible
        ),
        "matches": len(pairs),
        "extras": len(pred) - len(pairs),
        "tight": len(match_pairs(truth, pred, 0.05)),
        "missed": [t for i, t in enumerate(truth) if i not in pairs],
        "unmatched": [t for i, t in enumerate(pred) if i not in pairs.values()],
    }


def run(k, control):
    folder = Path("data", k)
    pairs, pose = load(k)
    tr, fr = pairs["base"]
    prior = read(folder / "prior.json")
    selected = {
        "id": k,
        "video_sha256": tr["video_sha256"],
        "hits": [{"time_s": t} for t in prior],
    }
    base = rescan(tr, fr, selected, *pairs["both"], pose, pairs["motion"])
    if base != sorted(prior + control["added_s"]):
        raise ValueError(f"Changed control calls for {k}")
    caches = [read(folder / (n + ".json")) for n in ("candidates", "zoom")]
    cal = folder / "cal.json"
    lens = (
        Lens.from_calibration(read(cal), tr["camera"]["image_size_px"])
        if cal.exists()
        else None
    )
    data = evidence(tr, fr, *pairs["both"], base, caches, pose, lens)
    ref = read(folder / "ref.json")
    old = score(ref, base)
    if (old["matches"], old["extras"], old["tight"]) != (
        control["matches"],
        control["extras"],
        control["matched50"],
    ):
        raise ValueError("Control mismatch")
    report = {"control": old}
    for count, name in enumerate(("duplicate", "serve", "return", "near")):
        args = dict(data)
        for field in ("service", "exchange", "near")[count:]:
            args[field] = []
        outcome = compete(base, **args)
        row = score(ref, outcome["hits_s"])
        row["gained"] = sorted(set(old["missed"]) - set(row["missed"]))
        row["lost"] = sorted(set(row["missed"]) - set(old["missed"]))
        report[name] = row
    return dict(scores=report, **outcome)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    controls = read(Path(__file__).with_name("reacquire-results.json"))["clips"]
    results = {}
    for k, row in controls.items():
        results[k] = run(k, row["combined"])
        print(k, results[k]["changes"], flush=True)
    with args.output.open("x") as stream:
        json.dump(results, stream, allow_nan=False, indent=2)

    if args.csv:
        with args.csv.open("x", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            columns = ("marks", "matches", "extras", "tight", "pairs", "adjacent")
            writer.writerow(["clip", "stage", *columns, "gained", "lost"])
            for key, record in results.items():
                for stage, row in record["scores"].items():
                    writer.writerow(
                        [
                            key,
                            stage,
                            *(row[c] for c in columns),
                            len(row.get("gained", [])),
                            len(row.get("lost", [])),
                        ]
                    )
