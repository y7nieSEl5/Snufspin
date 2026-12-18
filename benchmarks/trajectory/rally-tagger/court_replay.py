"""Generate and replay independent contact hypotheses on fixed reviewed clips."""

import hashlib
import json
from pathlib import Path

import numpy as np

from court_paths import build_view
from lens import Lens
from phase_pixels import PROFILES
from phase_replay import __file__ as dataset_file
from phase_replay import dataset
from refine_eval import decisions
from score import index, read_rows
from sequence_eval import valid
from serve_toss import correct
from unseen_review import prepare


def read(p):
    return json.loads(p.read_text())


def records(root, s, cache):
    snap = root / "review-29"

    expected = read(Path(dataset_file).with_name("serve-results.json"))
    for path, field in [
        ("frozen.json", "frozen_sha256"),
        ("assisted/session.json", "session_sha256"),
    ]:
        if hashlib.sha256((snap / path).read_bytes()).hexdigest() != expected[field]:
            raise ValueError("Review snapshot changed")

    session, _, frozen = prepare(snap)
    reviews = session.reviews(session.state)
    for k, r in index(read_rows(snap / "assisted/marks.jsonl")).items():
        tr = read(root / f"replay/{k}.jsonl")
        if (
            tr["id"] != k
            or tr["frame_times_s"] != session.clips[k]["times"]
            or r["hits_s"] != [tr["frame_times_s"][i] for i in reviews[k]["hit_frames"]]
        ):
            raise ValueError("Unmatched hit times")
        fr = read(root / f"replay/{k}-frame.jsonl")
        pose = read(root / f"raw/{k}/{k}-30.jsonl")
        calls = [(p["time_s"], p["score"]) for p in frozen[k]["sequence"]]
        if (
            r["assisted"] != expected["frozen_sha256"]
            or not r["complete"]
            or frozen[k]["video_sha256"] != tr["video_sha256"]
            or r.get("approx_s")
            or r.get("unknown_s")
        ):
            raise ValueError("Review changed")
        yield (
            k,
            tr,
            fr,
            pose,
            calls,
            dict(r, truth=r["hits_s"], unknown_s=[], approx_s=[]),
            None,
        )
    profiles = read(cache.parent / "lens.json")
    for k, r in dataset(s)[1].items():
        with np.load(cache / f"{k}-views.npz") as f:
            calls = dict(decisions(dict(f)))["sequence"]
        ref = read(cache / f"{k}-marks.json")
        yield (
            k,
            r["track"],
            r["frame"],
            r["dense"],
            calls,
            ref,
            Lens.from_calibration(
                profiles[PROFILES[k]], r["track"]["camera"]["image_size_px"]
            ),
        )


def build(root, s, cache, work, mode):
    with (work / f"{mode}.jsonl").open("w") as out:
        for k, tr, _, pose, _, _, lens in records(root, s, cache):
            folder = (
                root / "review-29/detection" / k if lens is None else work / "raw" / k
            )
            a = read(folder / "candidates.json")
            w = read(folder / "peaks.json")
            z = None if mode == "multi" else read(work / "zoom" / f"{k}.json")
            new = build_view(tr, a, w, pose if mode == "far" else None, z, lens)
            print(k, mode, len(tr["samples"]), len(new["samples"]), flush=True)
            print(json.dumps(dict(new, id=mode + "-" + k)), file=out)


def score(ref, calls):
    from score import match_pairs

    times = [t for t, _ in calls if valid(ref, t)]
    matched = dict(match_pairs(ref["truth"], times, 0.10))
    return {
        "matched": len(matched),
        "extras": len(times) - len(matched),
        "matched50": len(match_pairs(ref["truth"], times, 0.05)),
    }


def restarts(root, cache):
    files = []
    for suffix, stem in [("", "combined"), ("-frame", "frames")]:
        items = index(read_rows(cache / f"restart{suffix}.jsonl"))
        fresh = index(read_rows(root / f"replay/{stem}.jsonl"))
        items.update(
            {
                k[8:]: dict(v, id=k[8:])
                for k, v in fresh.items()
                if k.startswith("restart-")
            }
        )
        files.append(items)
    return files


MODES = ("multi", "zoom", "far")


def replay(root, s, cache, work):

    from court_contacts import additions, models, recover
    from service_phase import WEIGHTS, evaluate
    from timing_replay import score as exchange_score

    nets = models()
    old = read(Path(dataset_file).with_name("serve-results.json"))
    result = {
        "revision": old["revision"],
        "session_sha256": old["session_sha256"],
        "frozen_sha256": old["frozen_sha256"],
        "weights_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        "clips": {},
    }
    rest = restarts(root, cache)
    all_views = {
        m: [index(read_rows(work / f"{m}{suffix}.jsonl")) for suffix in ("", "-frames")]
        for m in MODES
    }
    for k, tr, fr, pose, calls, ref, _ in records(root, s, cache):
        base, edits = correct(tr, fr, calls)
        if (
            score(ref, calls) != old["clips"][k]["sequence"]
            or score(ref, base) != old["clips"][k]["trial"]
        ):
            raise ValueError("Reference replay differs")
        views = {
            name: [dict(file[name + "-" + k], id=k) for file in files]
            for name, files in all_views.items()
        }
        restart = [q[k] for q in rest]
        rows = recover(tr, base, views, pose, nets, restart)
        entry = {
            "marks": len(ref["truth"]),
            "sequence": score(ref, calls),
            "toss": score(ref, base),
        }
        if edits:
            post = evaluate(nets[2], tr, [t for _, t, _ in edits])
            entry["toss_check"] = [
                {
                    "action": action,
                    "start": t,
                    "peak_contact": float(p[:, 3].max()),
                    "peak_abort": float(p[:, 4].max()),
                }
                for (action, t, _), p in zip(edits, post, strict=True)
            ]
        for arm, names in [
            ("multi_only", ["multi"]),
            ("geometry", ["multi"]),
            ("multi_service", ["multi"]),
            ("zoom_service", ["multi", "zoom"]),
            ("far_only", ["far"]),
            ("unguarded", ["multi", "far"]),
            ("combined", ["multi", "far"]),
        ]:
            trial, changes = additions(
                base,
                {n: rows[n] for n in names},
                guard=arm != "unguarded",
                services={"geometry": "geometry", "multi_only": "off"}.get(
                    arm, "model"
                ),
            )
            entry[arm] = score(ref, trial)
            if arm == "unguarded":
                entry["unguarded_changes"] = changes
            if arm == "combined":
                entry["changes"] = changes
                if "live_s" in ref:
                    for label, items in [("toss", base), ("combined", trial)]:
                        summary = exchange_score(
                            ref["truth"],
                            [t for t, _ in items if valid(ref, t)],
                            ref["live_s"],
                        )
                        entry[label + "_intervals"] = {
                            key: summary[key] for key in ("intervals", "separated")
                        }
        result["clips"][k] = entry
        print(k, entry["combined"], changes, flush=True)
    if set(result["clips"]) != set(old["clips"]):
        raise ValueError("Incomplete replay")
    return result


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "s", "cache", "work"):
        p.add_argument(name, type=Path)
    p.add_argument("action", choices=[*MODES, "score"])
    a = p.parse_args()
    args = a.root, a.s, a.cache, a.work
    if a.action == "score":
        results = replay(*args)
        (a.work / "court-results.json").write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n"
        )
    else:
        build(*args, a.action)
