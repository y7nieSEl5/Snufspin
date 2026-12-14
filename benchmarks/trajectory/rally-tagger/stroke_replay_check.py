"""Compare the actual model replay against the old replay on unchanged contact times."""

import argparse
import json
from collections import Counter
from pathlib import Path

from score import match_pairs, read_rows
from shot_attributes import single


def compare(review, prior, new, labels, challenge):
    total = Counter()
    methods = {
        method: {name: Counter() for name in ("selected", "challenge", "all")}
        for method in ("rules", "network")
    }
    for ref in read_rows(review / "assisted/marks.jsonl"):
        k = ref["id"]
        reports = [single(folder / (k + ".jsonl")) for folder in (prior, new)]
        if (
            any(r["id"] != k or r["video_sha256"] != ref["video_sha256"] for r in reports)
            or labels[k]["video_sha256"] != ref["video_sha256"]
        ):
            raise ValueError("Wrong source")
        ts = [s["time_s"] for s in reports[0]["shots"]]
        if ts != [s["time_s"] for s in reports[1]["shots"]]:
            raise ValueError("Contacts changed")
        matched = {j for _, j in match_pairs(ref["hits_s"], ts, 0.1)}
        total.update(calls=len(ts), matched=len(matched))
        times = {round(t, 6): i for i, t in enumerate(ts)}
        selected = labels[k]["swings"]
        if {a[0] for a in selected} & {a[0] for a in challenge[k]}:
            raise ValueError("Overlapping labels")
        for method, report in zip(methods, reports, strict=True):
            shots = report["shots"]
            for i, s in enumerate(shots):
                if s["stroke"]:
                    methods[method]["all"]["matched" if i in matched else "unmatched"] += 1
            for name, examples in [("selected", selected), ("challenge", challenge[k])]:
                stats = methods[method][name]
                for t, p, y in examples:
                    s = shots[times[t]]
                    stats["total"] += 1
                    if not s["stroke"]:
                        stats["abstained"] += 1
                    elif s["track_id"] == p and s["stroke"][0] == y:
                        stats["agreed"] += 1
                    else:
                        stats["disagreed"] += 1
    return {"review": total, **methods}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("review", "prior", "new"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    root = Path(__file__).parent
    print(
        json.dumps(
            compare(
                args.review,
                args.prior,
                args.new,
                json.loads((root / "swing-review.json").read_text()),
                json.loads((root / "stroke-challenge.json").read_text()),
            ),
            indent=2,
        )
    )
