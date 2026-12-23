"""Trace frozen live-play residuals. Run with the 5c79b50 tagger on PYTHONPATH."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import contact_ownership as ownership
import flight_bank as bank
from benchmarks.trajectory.physlift.motion_replay import replay_times
from benchmarks.trajectory.physlift.motion_events import TRAIN, match_pairs, valid
from frame_score import peaks
from lens import Lens


def read(path):
    return json.loads(Path(path).read_text())


def nearby(times, t, width=0.1):
    return sorted(float(x) for x in times if abs(x - t) <= width)


def cases(meta, archive):
    v3 = {
        r["id"]: r["hits"] for r in map(json.loads, open(archive / "v3/events.jsonl"))
    }
    refs = read(archive / "refs.json")
    for k, ref in meta["refs"].items():
        assert refs[k] == ref
        if k in TRAIN:
            continue
        final = [t for t in meta["calls"][k]["live"] if valid(t, ref)]
        original = replay_times(archive / "release" / k, ref)
        hits = match_pairs(ref["truth"], final)
        old = dict(match_pairs(ref["truth"], original))
        misses = set(ref["truth"]) - {t for t, _ in hits}
        extra = set(final) - {t for _, t in hits}
        for t in sorted(misses | extra):
            yield dict(
                clip=k,
                t=t,
                group="extra" if t in extra else "archive" if t in old else "miss",
                archived=old.get(t),
                v3=nearby([x["time_s"] for x in v3[k + "_base"]], t, 0.35),
                live_near=nearby(final, t, 0.45),
            )


def stages(k):
    root = Path("rally-independent-0" + dict(c="2/review", d="3", e="4").get(k[0], ""))
    if k.startswith("u"):
        root = Path("rally-unseen-dec18")
    folder = root / "replay"
    data = read(root / "frozen.json")[k]
    seq = {
        n: [v["time_s"] for v in data[n]]
        for n in (
            "ball",
            "full",
            "timing",
            "phase",
            "sequence",
            "toss",
            "multi",
            "combined",
            "refined",
        )
        if n in data
    }
    if k[0] in "uc":
        cache = Path("physics-hit-replay/pairs/data") / k
        seq["prior"] = read(cache / "prior.json")
        seq["competitive"] = read("rally-independent-03/shot-trial/current.json")[k][
            "hits_s"
        ]
        pixel = Path("physics-hit-replay/rv/clips") / k
    else:
        cache = pixel = root / "raw" / k
        cmp = read(folder / f"{k}-competitive.json")
        seq.update(rescan=cmp["control_s"], competitive=cmp["hits_s"])
    return seq, cache, pixel


def evidence(track, frame, t, ratings):
    ts = np.array(frame["frame_times_s"])
    p = np.array(frame["probabilities"])[:, 0]
    loc = np.flatnonzero(abs(ts - t) <= 0.1)
    i = loc[p[loc].argmax()]
    times = [s["time_s"] for s in track["samples"]]
    return dict(
        samples=[sum(0.02 < (x - t) * sign <= 0.16 for x in times) for sign in (-1, 1)],
        max_hit=float(p[i]),
        maximum_at=float(ts[i]),
        peaks=[(u, q) for u, q in peaks(frame, 0, 0.2) if abs(u - t) <= 0.25],
        context=[(u, q) for u, q in ratings if abs(u - t) <= 0.25],
    )


def rejection(turn, clock, frames):
    """First failed reversal condition in flight_bank at 5c79b50."""
    t, a, b, _, _, (cost, c, _, q) = turn
    vx = a.velocity[0]
    wx, wy = b.velocity
    if cost > 0.48 or c > 1.1 or q[1] > 0.15:
        return "reach"
    if vx * wx >= 0 or abs(vx - wx) < 400:
        return "horizontal"
    if not (bank.norm(b.velocity) > 350 and wy < 0 or q[1] < -0.35 and wy > 100):
        return "exit"
    for leg, sign in ((a, -1), (b, 1)):
        side = [s for i, _, _, s in bank.observations(leg) if (clock[i] - t) * sign > 0]
        if len(side) < 7 or side.count("strong") < 4:
            return "support"
    return "continuation" if bank.continues(clock, frames, a, t) else "pass"


def trace(k, items, meta, tracks):
    data = read(f"rally-independent-04/continuity/data/{k}.json")
    context = read("rally-independent-04/context-model.json")
    views, prev = data["views"], data["previous"]
    assert (
        ownership.detect(**data, context=context)["hits_s"] == meta["calls"][k]["live"]
    )
    seq, cache, pixel = stages(k)
    seq.update(
        near=sorted(seq["competitive"] + prev["near_serve_s"]),
        flight=prev["hits_s"],
        live=meta["calls"][k]["live"],
    )
    track = views["base"][0]
    caches = [read(cache / f"{name}.json") for name in ("candidates", "zoom", "peaks")]
    lens = (
        Lens.from_calibration(
            read(cache / "cal.json"), track["camera"]["image_size_px"]
        )
        if (cache / "cal.json").exists()
        else None
    )
    prior = dict(prev, hits_s=seq["near"])
    with np.load(pixel / f"{k}-pixels.npz") as f:
        pixels = dict(f)
    replay = bank.detect(track, prior, caches, data["pose"], lens, pixels)
    assert replay["hits_s"] == prev["hits_s"], (k, replay["hits_s"], prev["hits_s"])
    clock, frames, scale = bank.prepare(track, caches, lens)
    people = bank.players(track, data["pose"], scale)
    outgoing, incoming = bank.legs(clock, frames)
    motion = bank.motion_points(pixels, track, lens, clock)
    center, unit = bank.baseline(track)
    options = list(bank.reversals(clock, frames, outgoing, incoming, people))
    options.extend(
        bank.fan(clock, frames, scale, people, incoming, center / scale, motion)
    )
    options.extend(bank.tosses(clock, frames, center / scale, unit / scale, outgoing))
    turns = list(bank.turns(outgoing, incoming, people))
    ratings = {
        n: ownership.predict(ownership.candidates(*v), context)
        for n, v in views.items()
    }
    for item in items:
        t = item["t"]
        item["stage"] = {n: nearby(c, t, 0.25) for n, c in seq.items()}
        item["views"] = {n: evidence(*v, t, ratings[n]) for n, v in views.items()}
        item["compact"] = {}
        for name in ("far", "restart"):
            points = ownership.path(views[name][0])
            for u, p in item["views"][name]["context"]:
                if abs(u - t) > 0.1 or p < 0.5:
                    continue
                flight = ownership.window(points, u, -0.01, 0.25)
                info = dict(
                    time=u,
                    score=p,
                    blocked_by=nearby(prev["hits_s"], u, 0.45),
                    approach=len(ownership.window(points, u, -0.15, -0.01)),
                    departure=len(flight),
                )
                if len(flight) >= 5:
                    point, velocity, rms = ownership.fit(flight, u)
                    info.update(
                        rms=float(rms),
                        point=point.tolist(),
                        velocity=velocity.tolist(),
                        delay=float(flight[0, 0] - u),
                        span=float(np.ptp(flight[:, 0])),
                    )
                item["compact"].setdefault(name, []).append(info)
        item["legs"] = [
            len(nearby([a.time for a in group], t, 0.26))
            for group in (incoming, outgoing)
        ]
        item["turns"] = Counter(
            rejection(a, clock, frames) for a in turns if abs(a[0] - t) <= 0.1
        )
        item["proposals"] = [
            (p.kind, p.time) for p in options if abs(p.time - t) <= 0.1
        ]
        item["removed"] = [
            r for r in prev["flight_rejections"] if abs(r["time_s"] - t) <= 0.1
        ]
        original = tracks[k + "_base"]["samples"]
        item["tracks"] = {}
        for n, samples in [("archive", original)] + [
            (n, v[0]["samples"]) for n, v in views.items()
        ]:
            item["tracks"][n] = [
                [round((s["time_s"] - t) * 1000), *np.round(s["pixel"], 1)]
                for s in samples
                if abs(s["time_s"] - t) <= 0.2
            ]
        print(
            k,
            round(t, 3),
            item["group"],
            item["v3"],
            item["archived"],
            {n: [round(u, 3) for u in c] for n, c in item["stage"].items() if c},
            "legs",
            item["legs"],
            item["turns"],
            len(item["proposals"]),
            *(
                f"{n} {v['samples']} {v['max_hit']:.2f} {[(round(u - t, 3), round(p, 2)) for u, p in v['context']]}"
                for n, v in item["views"].items()
            ),
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    meta = read("motion-audit-8546458/meta.json")
    records = list(cases(meta, args.archive))
    assert Counter(r["group"] for r in records) == dict(archive=7, miss=16, extra=7)
    tracks = {r["id"]: r for r in map(json.loads, open(args.archive / "tracks.jsonl"))}
    for k in sorted({r["clip"] for r in records}):
        trace(k, [r for r in records if r["clip"] == k], meta, tracks)
    args.output.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
