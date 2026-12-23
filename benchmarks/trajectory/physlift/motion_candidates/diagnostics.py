"""Post-inference diagnostics on saved review clicks and frozen references only."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from evaluate import ARMS, TRAIN, evaluate, read
from flight_bank import line, players
from propose import SOURCES, Lens, bodies


def raw(lens, xy):
    if not lens or not lens.d.size or not len(xy):
        return xy
    rays = (xy - lens.k[:2, 2]) / lens.k.diagonal()[:2]
    if lens.fisheye:
        return cv2.fisheye.distortPoints(
            rays.reshape(-1, 1, 2), lens.k, lens.d
        ).reshape(-1, 2)
    return cv2.projectPoints(
        np.column_stack((rays, np.ones(len(rays)))),
        np.zeros(3),
        np.zeros(3),
        lens.k,
        lens.d,
    )[0].reshape(-1, 2)


def support(obs, click, lens):
    """Count distinct marked exposures on one segment, strictly on its side of contact."""
    f = obs[:, :, 0].astype(int)
    mask = np.isin(f, list(click))
    if not mask.any():
        return np.zeros(len(obs), int)
    target = np.array([click[i] for i in f[mask]])
    mask[mask] = (
        np.linalg.norm(raw(lens, obs[mask, 1:].astype(float)) - target, axis=1) <= 12
    )
    return mask.sum(1)


def inspect(case, rows, z, people, results):
    k = case.split("-")[0]
    cal = Path("data") / k / "cal.json"
    lens = Lens.from_calibration(read(cal), [1920, 1088]) if cal.exists() else None
    i = int(rows[0]["contact"])
    ts, frames = z["ts"], z["frame"]
    t = ts[i]
    visible = {
        int(r["frame"]): [float(r["x"]), float(r["y"])]
        for r in rows
        if r["status"] == "visible"
    }
    assert all(abs(ts[int(r["frame"])] - float(r["time_s"])) < 1e-5 for r in rows)
    view = read(Path("data") / k / "views.json")
    persons = bodies([t], players(view["views"]["base"][0], view["pose"], 1.0))
    info = {"time": t, "frames": len(visible), "people": len(persons), "reachable": {}}
    for src in SOURCES:
        sides = []
        for suffix, sign in (("_in", -1), ("_out", 1)):
            key = src + suffix
            obs = z[key + "_obs"]
            clicks = {f: p for f, p in visible.items() if sign * (f - i) > 0}
            count = support(obs, clicks, lens)
            # Only legs whose measured end is on the proper side, up to 90ms away.
            gap = sign * (ts[obs[:, 0, 0].astype(int)] - t)
            count[(gap < 0) | (gap > 0.090001)] = 0
            reachable = 0
            for j in np.flatnonzero(count >= 3):
                measured = obs[j, obs[j, :, 0] >= 0]
                times = ts[measured[:, 0].astype(int)]
                start, velocity, _ = line(times, measured[:, 1:].astype(float))
                at = start + velocity * (t - times[0])
                if np.any(
                    np.linalg.norm(persons[:, 1:3] - at, axis=1) <= 1.35 * persons[:, 3]
                ):
                    reachable = max(reachable, int(count[j]))
            info["reachable"][key] = reachable
            win = z[key + "_win"]
            picked = np.r_[count, 0][win]
            sides.append(
                [
                    int(count.max(initial=0)),
                    int(picked[frames == i].max(initial=0)),
                    int(picked[abs(ts[frames] - t) <= 0.10].max(initial=0)),
                ]
            )
        info[src] = sides
    for j, arm in enumerate(ARMS):
        allowed = SOURCES if arm == "both" else [arm]
        # Inspect the highest mean person score inside the timing window, before smoothing.
        ix = np.flatnonzero(abs(ts[frames] - t) <= 0.1)
        if not len(ix):
            continue
        b = ix[people[j, ix].argmax()]
        contributions = {}
        for src in allowed:
            for suffix, sign in (("_in", -1), ("_out", 1)):
                key = src + suffix
                w = z[key + "_win"][b]
                if w >= 0:
                    obs = z[key + "_obs"][w : w + 1]
                    clicks = {f: p for f, p in visible.items() if sign * (f - i) > 0}
                    contributions[key] = int(support(obs, clicks, lens)[0])
        calls = results[arm]["calls"]["standalone"][k]
        info[arm + "_peak"] = {
            "time": ts[frames[b]],
            "p": float(people[j, b]),
            "evidence": contributions,
            "called": any(abs(q - t) <= 0.1 for q in calls),
        }
    return info


def audit(meta, results, persons):
    with open("distances.csv") as f:
        rows = list(csv.DictReader(f))
    cases = sorted(
        {r["case"] for r in rows if r["live"] == "True" and r["event"] == "hit"}
    )
    reviewed, additions = {}, []
    for k in sorted(meta["refs"].keys() - TRAIN):
        relevant = [c for c in cases if c.startswith(k + "-")]
        extra = [r for r in results["both"]["accepted"] if r[1] == k]
        if not (extra or relevant):
            continue
        with np.load(f"features/{k}.npz") as f:
            z = dict(f)
        people = np.mean([p[k] for p in persons], axis=0)
        for c in relevant:
            reviewed[c] = inspect(
                c, [r for r in rows if r["case"] == c], z, people, results
            )
        truth = meta["refs"][k]["truth"]
        for s, _, t in extra:
            ix = np.flatnonzero(abs(z["ts"][z["frame"]] - t) <= 0.033)
            b = ix[people[2, ix].argmax()]
            legs = {}
            for src in SOURCES:
                for suffix in ("_in", "_out"):
                    key = src + suffix
                    a = z[key][b]
                    if a[0]:
                        legs[key] = {
                            "frames": int(a[0]),
                            "height": a[-1],
                            "travel": a[4],
                            "velocity": a[10:12].tolist(),
                            "wrist": a[7],
                            "reach": a[6],
                            "relative": a[8:10].tolist(),
                        }
            additions.append(
                {
                    "k": k,
                    "t": t,
                    "score": s,
                    "dt": min(abs(t - y) for y in truth),
                    "outside": t < min(truth) or t > max(truth),
                    "legs": legs,
                }
            )
    assert (
        len(additions) == results["both"]["augment"]["calls"] - results["live"]["calls"]
    )
    return reviewed, additions


if __name__ == "__main__":
    seeds = (17, 41, 73)
    meta = read(Path("data/meta.json"))
    files = [np.load(f"scores-{s}.npz") for s in seeds]
    probs = {k: np.mean([f[k] for f in files], 0) for k in meta["refs"]}
    r = evaluate(meta, probs)
    assert r["both"]["calls"] == read(Path("results.json"))["both"]["calls"]
    corrected = evaluate(meta, probs, read(Path("derived-truth.json")))
    by_seed = [evaluate(meta, f) for f in files]

    def brief(result):
        return {
            arm: {
                m: [result[arm][m][key] for key in ("matches", "extra", "tight")]
                for m in ("standalone", "equal", "augment")
            }
            for arm in ARMS
        }

    review, extra = {}, []
    if Path("person-17.npz").exists():
        review, extra = audit(meta, r, [np.load(f"person-{s}.npz") for s in seeds])
    report = {
        "cases": review,
        "extra": extra,
        "corrected": brief(corrected),
        "seeds": list(map(brief, by_seed)),
    }
    Path("diagnostics.json").write_text(json.dumps(report, indent=2))
    for case, v in review.items():
        print(
            case,
            v["wasb"],
            v["motion"],
            v["both_peak"]["evidence"],
            v["both_peak"]["called"],
        )
    print(report["corrected"], report["seeds"])
