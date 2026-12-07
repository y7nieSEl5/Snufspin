"""Do shot-specific predicted spins improve on the same predictions reassigned across shots?"""
import csv
import json
from pathlib import Path

import numpy as np

from magnus import Curve, run, summary, visible_event
from magnus_weight import intervals


def main():
    cal = json.loads(Path("magnus-results.json").read_text())["calibration"]
    weight = json.loads(Path("magnus-weight.json").read_text())["weight"]
    contacts = json.loads(Path("../bounce-plane/contacts.json").read_text())
    prior = json.loads(Path("../bounce-plane/results.json").read_text())["prior_sd"]["offset"]
    regions = {}
    for r in map(json.loads, open("test.jsonl")):
        if r["supported"] and r["spin_label"] is not None and visible_event(
            r, Curve(r["supported"]), contacts[r["id"]]
        ):
            regions.setdefault(r["region"], []).append((r["id"],r["spin_predicted"]))
    rng = np.random.default_rng(713)
    shuffled = {}
    for region, group in sorted(regions.items()):
        group.sort()
        rng.shuffle(group)
        for i, (shot, _) in enumerate(group):
            shuffled[shot,region] = group[i-1][1]
    rows = run("test",[("shuffled",weight)],cal,contacts,prior,shuffled)
    # Use the shuffled arm as the comparator for this paired bootstrap.
    for r in rows:
        r["arm"] = "drag"
    with open("magnus-weight-views.csv") as f:
        for r in csv.DictReader(f):
            if r["arm"] == "predicted":
                rows.append(dict(shot=r["shot"],region=int(r["region"]),arm=r["arm"],high=r["high"]=="True",
                                 ok=r["ok"]=="True", path_m=float(r["path_m"]),speed_kmh=float(r["speed_kmh"])))
    report = {}
    for name, subset in (("all",rows),("high_spin",[r for r in rows if r["high"]])):
        report[name] = dict(shuffled=summary([r for r in subset if r["arm"]=="drag"]),
                            predicted_minus_shuffled_ci95=intervals(subset,"predicted"))
    Path("magnus-shuffle.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
