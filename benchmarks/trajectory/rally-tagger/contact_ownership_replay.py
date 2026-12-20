"""Compare each ownership pass independently against identical saved flight calls."""

import argparse
import json
from collections import Counter
from pathlib import Path

from competitive_replay import score

from contact_ownership import PASSES, detect


def replay(bundle, context, ref):
    old = bundle["previous"]
    control = score(ref, old["hits_s"])
    results = {"flights": control}
    for mode in (*PASSES, "combined"):
        active = PASSES if mode == "combined" else [mode]
        new = detect(**bundle, context=context, passes=active)
        metrics = score(ref, new["hits_s"])
        results[mode] = {
            **metrics,
            "lost": sorted(set(metrics["missed"]) - set(control["missed"])),
            "gained": sorted(set(control["missed"]) - set(metrics["missed"])),
            "added": new["ownership_added"],
            "removed": new["ownership_removed"],
            "hits_s": new["hits_s"],
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "context", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    context = json.loads(args.context.read_text())
    results = {}
    totals = {name: Counter() for name in ("flights", *PASSES, "combined")}
    for path in sorted(args.directory.glob("*.json")):
        bundle = json.loads(path.read_text())
        if bundle["previous"]["id"] != path.stem:
            raise ValueError(f"Wrong clip for {path}")
        rows = replay(bundle, context, json.loads(path.with_suffix(".ref").read_text()))
        results[path.stem] = rows
        for mode, row in rows.items():
            totals[mode].update(
                {key: x for key, x in row.items() if isinstance(x, int)}
            )
        print(
            path.stem, [(r["matches"], r["extras"]) for r in rows.values()], flush=True
        )
    if not results:
        parser.error("No staged clips")
    for name, total in totals.items():
        print(name, dict(total))
    with args.output.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
