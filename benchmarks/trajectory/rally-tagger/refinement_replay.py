"""Paired development replay against the unchanged combined selector."""

from pathlib import Path

import court_replay
from court_contacts import additions, models, recover
from court_replay import read, records, restarts, score
from score import index, read_rows
from serve_toss import correct
from unseen_review import evaluate, prepare

HERE = Path(court_replay.__file__).parent


def batch(root):
    snap = root / "review-28"
    session, _, frozen = prepare(snap)
    expected = read(HERE / "independent-results.json")
    if evaluate(session, frozen) != expected:
        raise ValueError("Frozen review changed")
    reviews = session.reviews(session.state)
    refs = expected["clips"]
    files = [
        index(
            r
            for g in ("early", "middle", "late")
            for r in read_rows(root / f"replay/{g}{suffix}.jsonl")
        )
        for suffix in ("", "-frames")
    ]
    for k, r in refs.items():

        def view(name, k=k):
            return tuple(dict(x[name + "-" + k], id=k) for x in files)

        tr, fr = view("base")
        pose = read(root / f"raw/{k}/{k}-30.jsonl")
        if (
            tr["video_sha256"] != frozen[k]["video_sha256"]
            or tr["frame_times_s"] != session.clips[k]["times"]
            or r["combined"]["excluded_marks"]
        ):
            raise ValueError("Different source, timing or mark policy")
        ref = {
            "truth": [tr["frame_times_s"][j] for j in reviews[k]["hit_frames"]],
            "unknown_s": [],
            "approx_s": [],
        }
        combined = [(q["time_s"], q["score"]) for q in frozen[k]["combined"]]
        yield (
            k,
            tr,
            fr,
            pose,
            combined,
            ref,
            {name: view(name) for name in ("multi", "far")},
        )


def earlier(old, s, nets):
    cache = s / "continuous-8fnAYv/v2"
    rest = restarts(old, cache)
    all_views = {
        m: [
            index(read_rows(old / "next" / f"{m}{suffix}.jsonl"))
            for suffix in ("", "-frames")
        ]
        for m in ("multi", "far")
    }
    expected = read(HERE / "court-results.json")["clips"]
    for k, tr, fr, pose, calls, ref, _ in records(old, s, cache):
        restart = [q[k] for q in rest]
        views = {
            name: [dict(file[name + "-" + k], id=k) for file in files]
            for name, files in all_views.items()
        }
        base, _ = correct(tr, fr, calls)
        rows = recover(tr, base, views, pose, nets, restart)
        combined, changes = additions(base, rows)
        if (
            score(ref, combined) != expected[k]["combined"]
            or changes != expected[k]["changes"]
        ):
            raise ValueError(k)
        yield k, tr, fr, pose, combined, ref, views


def compare(ref, base, calls):
    from score import match_pairs
    from sequence_eval import valid
    from timing_replay import score as exchange

    def pairs(items):
        ts = [t for t, _ in items if valid(ref, t)]
        return {i: ts[j] for i, j in match_pairs(ref["truth"], ts, 0.10)}

    before, after = pairs(base), pairs(calls)
    stats = score(ref, calls)
    stats["lost"] = len(before.keys() - after.keys())
    stats["moved"] = sum(before[i] != after[i] for i in before.keys() & after.keys())
    if "live_s" in ref:
        counts = exchange(
            ref["truth"], [t for t, _ in calls if valid(ref, t)], ref["live_s"]
        )
        stats.update({key: counts[key] for key in ("separated", "intervals")})
    return stats


def replay(root, old, s):
    import itertools
    from collections import Counter

    from contact_refinement import MODES, apply, propose

    nets = models()
    report = {"pooled": {}, "clips": {}}
    for k, tr, _, pose, calls, ref, views in itertools.chain(
        batch(root), earlier(old, s, nets)
    ):
        group = k if k == "v4" else k[0] if k[0] in ("b", "u") else "controls"
        pooled = report["pooled"].setdefault(group, {"marks": 0})
        pooled["marks"] += len(ref["truth"])
        proposals = propose(tr, calls, views, pose, nets)
        entry = {"marks": len(ref["truth"])}
        variants = {
            "baseline": [],
            **{m: [q for q in proposals if q["reason"] == m] for m in MODES},
            "add_only": [q for q in proposals if q["previous"] is None],
            "full_frame": propose(tr, calls, {"multi": views["multi"]}, pose, nets),
            "without_added_pose": propose(tr, calls, views, None, nets),
            "all": proposals,
        }
        for label, rows in variants.items():
            out, edits = apply(calls, rows)
            stats = compare(ref, calls, out)
            pooled.setdefault(label, Counter()).update(stats)
            if label in ("baseline", "all"):
                entry[label] = stats
            if label == "all":
                entry["changes"] = edits
        report["clips"][k] = entry
        print(k, entry["all"], entry["changes"], flush=True)
    if (
        report["clips"].keys()
        != read(HERE / "independent-results.json")["clips"].keys()
        | read(HERE / "court-results.json")["clips"].keys()
    ):
        raise ValueError("Missing clips")
    return report


if __name__ == "__main__":
    import argparse
    import json

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("batch", "earlier", "september", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    result = replay(args.batch, args.earlier, args.september)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
