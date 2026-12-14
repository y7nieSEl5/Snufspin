"""Compare frozen tagger interventions under the original review masks."""

import argparse
import json

import numpy as np

from adapt_score import found, groups, valid
from detect_contacts import select
from frame_score import peaks
from impact_peaks import DEST
from score import index, read_rows
from stereo_score import summarize
from wasb_adapt import OUT, load


def mean(*signals):
    if any(s["frame_times_s"] != signals[0]["frame_times_s"] for s in signals):
        raise ValueError("Different event clocks")
    return dict(
        signals[0], probabilities=np.mean([s["probabilities"] for s in signals], axis=0).tolist()
    )


def report(folders, combinations):
    new = index(r for folder in folders for r in read_rows(DEST / folder / "pred/frames.jsonl"))
    tuned = index(read_rows(OUT / "replay-240/pred/frames.jsonl"))
    misses = load(OUT / "misses.json")
    result = {}
    for suite, key, ref, truth, signals, combo, _, old in groups():
        other = {k.split("-", 1)[1]: r for k, r in new.items() if k.startswith(key + "-")}
        if not other:
            continue
        table = result.setdefault(
            suite, {"truth": {}, "calls": {}, "bounces": {}, "bt": {}, "paired": {}}
        )
        table["truth"][key] = truth
        base = signals["original"]
        hard = {
            i
            for i, t in enumerate(truth)
            if any(m["id"] == key and m["time_s"] == t for m in misses)
        }
        variants = {
            "original": base,
            "extend": signals["extend"],
            "tuned": tuned[key + "-tuned"],
            **other,
        }
        variants["prev"] = mean(variants["extend"], variants["tuned"])
        for combo_name in combinations:
            variants[combo_name] = mean(*(variants[name] for name in combo_name.split("+")))
        events = [e for e in ref.get("events", []) if e["kind"] == "bounce"]
        mask = dict(ref, approx_s=[e["time_s"] for e in events if e.get("uncertain")])
        if suite != "historical":
            table["bt"][key] = [e["time_s"] for e in events if valid(e["time_s"], mask)]
        for name, signal in variants.items():
            if signal["frame_times_s"] != base["frame_times_s"]:
                raise ValueError("Frame clock mismatch")
            if suite != "historical":
                table["bounces"].setdefault(name, {})[key] = [
                    t for t, _ in peaks(signal, 1, 0.55) if valid(t, mask)
                ]
            contacts, _ = select(key, old, signal)
            for arm, calls in [
                (name, [t for t, _ in peaks(signal, 0, 0.55)]),
                ("v3_" + name, [x["time_s"] for x in contacts]),
            ]:
                filtered = [t for t in calls if valid(t, ref)]
                if arm == "v3_original" and filtered != combo:
                    raise ValueError("Original decision mismatch")
                table["calls"].setdefault(arm, {})[key] = filtered
                matched = found(truth, filtered)
                table["paired"].setdefault(arm, {})[key] = [
                    len(matched),
                    len(filtered),
                    len(hard & matched),
                ]
    for suite, g in result.items():
        g["hits"] = summarize(g.pop("truth"), g.pop("calls"))
        if g["bt"]:
            g["bounces"] = summarize(g["bt"], g["bounces"])
        del g["bt"]
        print(suite)
        for k, d in g["hits"].items():
            if not k.startswith("v3_"):
                print(k, d["matched"], d["calls"], d["f1"], *g["paired"][k].values())
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output")
    p.add_argument("folders", nargs="+")
    p.add_argument("--means", nargs="*", default=[])
    a = p.parse_args()
    (DEST / (a.output + ".json")).write_text(json.dumps(report(a.folders, a.means), indent=2))
