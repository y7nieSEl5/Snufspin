"""Post-review gate ablations. Exploratory only, including a rule informed by C4."""

import json
from pathlib import Path

import numpy as np
from reacquire_select import merge
from sequence_eval import valid

from joint_direction import TRAIN, load
from joint_paths import read
from joint_replay import score


def uninterrupted(track, t):
    """Reject a well-observed single transit with no visible deflection."""
    samples = [r for r in track["samples"] if abs(r["time_s"] - t) <= 0.20]
    if len(samples) < 8:
        return False
    dt = np.array([r["time_s"] - t for r in samples])
    if (dt < 0).sum() < 4 or (dt > 0).sum() < 4 or dt[0] > -0.10 or dt[-1] < 0.10:
        return False
    xy = np.array([r["pixel"] for r in samples])
    a = np.column_stack((np.ones(len(dt)), dt))
    fit = a @ np.linalg.lstsq(a, xy, rcond=None)[0]
    width = track["camera"]["image_size_px"][0]
    return bool(np.max(np.linalg.norm(xy - fit, axis=1)) <= 6 * width / 1920)


def gate_additions(rows, gate, pairs):
    def accept(r):
        if gate == "transit":
            return r["flight"] and not uninterrupted(pairs[r["mode"]][0], r["t"])
        if gate == "no_checks":
            return True
        if gate == "phase":
            return r["phase"]
        if gate == "flight":
            return r["flight"]
        if gate == "both":
            return r["phase"] and r["flight"]
        if gate == "any_phase":
            # Each view contributes probability, contact, bounce and raw hit.
            return r["flight"] and max(r["x"][3:14:4]) >= 0.8
        raise ValueError(gate)

    if gate == "player_flight":
        return [r["t"] for r in rows if r["mode"] == "player" and r["flight"]]
    return merge(
        *[[r["t"] for r in rows if r["mode"] == n and accept(r)] for n in ("player", "physics")]
    )


def compare():
    summary = read(Path("summary.json"))
    clips = {}
    for k in Path("keys").read_text().split():
        if k in TRAIN:
            continue
        ref = read(Path("data", k, "ref.json"))
        prior = read(Path("data", k, "prior.json"))
        calls = read(Path("results", k + ".json"))
        rows = read(Path("verify", k + ".json"))
        pairs, _ = load(k)
        result = {}
        for gate in (
            "player_flight",
            "transit",
            "both",
            "phase",
            "flight",
            "any_phase",
            "no_checks",
        ):
            checks = gate_additions(rows, gate, pairs)
            if gate == "no_checks" and checks != calls["joint_dir_raw"]:
                raise ValueError("Different peak order")
            extra = merge(calls["control"], checks)
            result[gate] = dict(
                score(ref, prior, extra), added=sorted(set(extra) - set(calls["control"]))
            )
        for gate, trial in result.items():
            if any(not valid(ref, t) for t in trial["added"]):
                raise ValueError("Unscored addition")
            original = summary[k]["control"]
            trial["gained"] = sorted(set(original["missed"]) - set(trial["missed"]))
        clips[k] = result
    return clips


if __name__ == "__main__":
    clips = compare()
    Path("gates.json").write_text(json.dumps(clips, allow_nan=False))
    for gate in next(iter(clips.values())):
        print(
            gate,
            [sum(c[gate][x] for c in clips.values()) for x in ("matches", "extras", "tight")],
        )
        if gate in ("transit", "flight", "any_phase"):
            print({k: c[gate]["added"] for k, c in clips.items() if c[gate]["added"]})
