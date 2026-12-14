"""Verify the blinded September export against both frozen replays and score once per mark."""

import argparse
import json
import random
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from contact_sequence import candidates, predict, select, support, swings
from score import match_pairs, read_rows

AUDIT = "stroke-audit-c817e21aa6944d3a"
EXCLUDE = {"other", "no hit", "unclear"}
LABELS = {s + " " + k for s in ("near", "far") for k in ("forehand", "backhand")}


def label(shot):
    if shot is None:
        return "missed"
    if not shot["stroke"]:
        return "abstained"
    return shot["camera_side"] + " " + shot["stroke"]


def trace_selection(review, k, times, unmatched):
    (track,) = read_rows(review / f"tracks/{k}/contact-input.jsonl")
    (frames,) = read_rows(review / f"tracks/{k}/pred/frames.jsonl")
    (players,) = read_rows(review / f"tracks/{k}-players.jsonl")
    context = json.loads((review / "context/context-model.json").read_text())
    ratings = support(predict(candidates(track, frames), context), swings(players, track))
    if [t for t, _ in select(ratings)] != times:
        raise ValueError("Hit selector failed to reproduce the frozen replay")
    rejected = [(t, float(p)) for t, p in ratings if p < 0.5]
    extra = match_pairs(unmatched, [t for t, _ in rejected], 0.1)
    return rejected, {
        "unmatched_marks": len(unmatched),
        "rejected": len(rejected),
        "extra_matches": len(extra),
    }


def rebuild(review, prior, model):
    selection = {}
    pool, hands = [], {}
    for ref in sorted(read_rows(review / "assisted/marks.jsonl"), key=lambda r: r["id"]):
        k = ref["id"]
        reports = [json.loads((folder / f"{k}.jsonl").read_text()) for folder in (prior, model)]
        if not ref["complete"] or any(
            r["id"] != k or r["video_sha256"] != ref["video_sha256"] for r in reports
        ):
            raise ValueError("Wrong recording or incomplete hit review")
        old, new = [r["shots"] for r in reports]
        times = [s["time_s"] for s in new]
        if times != [s["time_s"] for s in old]:
            raise ValueError("Replays have different contact times")
        # Track slot names can be reversed relative to the camera.
        for s in new:
            if s["track_id"] and s["camera_side"]:
                hand = reports[1]["hand_profiles"][s["track_id"]]["hand"]
                key = (k, s["camera_side"])
                if hands.setdefault(key, hand) != hand:
                    raise ValueError("Ambiguous camera-side hand")
        pairs = dict(match_pairs(ref["hits_s"], times, 0.1))
        unmatched = [t for i, t in enumerate(ref["hits_s"]) if i not in pairs]
        rejected, selection[k] = trace_selection(review, k, times, unmatched)
        owners = {v: i for i, v in pairs.items()}
        for i, t in enumerate(ref["hits_s"]):
            j = pairs.get(i)
            shot = new[j] if j is not None else None
            frozen = {
                "clip": k,
                "t": t,
                "index": i,
                "prediction": label(shot),
                "hand": shot["racket_hand"] if shot else None,
                "detected": shot["time_s"] if shot else None,
            }
            detail = {"rules": label(old[j] if j is not None else None)}
            if shot is None and times:
                detail["rejected_within_100ms"] = [
                    {"t": u, "score": p} for u, p in rejected if abs(u - t) <= 0.1
                ]
                nearest = min(range(len(times)), key=lambda n: abs(times[n] - t))
                detail.update(
                    nearest_s=times[nearest],
                    nearest_label=label(new[nearest]),
                    nearest_matched_index=owners.get(nearest),
                )
            pool.append((frozen, detail))
    if len(pool) != 304:
        raise ValueError("Wrong sampling pool")
    selected = sorted(random.Random(731).sample(pool, 40), key=lambda p: (p[0]["clip"], p[0]["t"]))
    digest = sha256(json.dumps([r for r, _ in selected], sort_keys=True).encode()).hexdigest()
    if "stroke-audit-" + digest[:16] != AUDIT:
        raise ValueError("Frozen sample or model predictions changed")
    return selected, hands, selection


def outcome(answer, pred):
    if pred in ("missed", "abstained"):
        return pred
    if pred not in LABELS:
        raise ValueError("Unknown prediction")
    if answer == pred:
        return "correct"
    return "wrong_player" if answer.split()[0] != pred.split()[0] else "wrong_stroke"


def evaluate(export, selected, hands):
    if export["id"] != AUDIT or export["complete"] is not True:
        raise ValueError("Wrong or incomplete audit")
    results = {m: defaultdict(Counter) for m in ("prediction", "rules")}
    excluded, examples = Counter(), []
    for row, (frozen, detail) in zip(export["rows"], selected, strict=True):
        if {k: v for k, v in row.items() if k != "answer"} != frozen:
            raise ValueError("Audit row differs from frozen replay")
        answer = row["answer"]
        examples.append({**row, **detail})
        if answer in EXCLUDE:
            excluded[answer] += 1
            continue
        if answer not in LABELS:
            raise ValueError("Invalid or missing answer")
        for method, groups in results.items():
            status = outcome(answer, examples[-1][method])
            for group in ["all", *answer.split(), row["clip"]]:
                groups[group].update(total=1)
                groups[group][status] += 1
    checks = []
    for clip, sides in export.get("hands", {}).items():
        for side, answer in sides.items():
            if answer in ("right", "left"):
                checks.append(
                    {
                        "clip": clip,
                        "side": side,
                        "answer": answer,
                        "prediction": hands.get((clip, side)),
                    }
                )
    return {
        "id": AUDIT,
        "excluded": excluded,
        "network": results["prediction"],
        "rules": results["rules"],
        "hand_checks": checks,
        "rows": examples,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("review", "prior", "model", "answers"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    data = args.answers.read_bytes()
    selected, hands, selection = rebuild(args.review, args.prior, args.model)
    report = evaluate(json.loads(data), selected, hands)
    report["selection_all_marks"] = selection
    print(json.dumps({"answers_sha256": sha256(data).hexdigest(), **report}, indent=2))
