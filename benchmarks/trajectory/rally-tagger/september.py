"""Freeze the September comparison and prepare a separate assisted hit and play review."""

import argparse
import hashlib
import json
from bisect import bisect_left
from pathlib import Path

from annotate import Session, blind_batch, require
from retention import evaluate
from score import index, read_rows

KEYS = ("t1", "t2", "t3")
VERSION = "6c7f9eac2f1e198ed23b8a2d69474739221b3390"


def draft_marks(times, hits, live):
    """Draft only. Smooth 10 Hz activity and include contact neighborhoods, never proposed cuts."""
    states = []
    for i in range(len(live)):
        region = live[max(0, i - 5) : i + 6]
        states.append(sum(region) >= 0.5 * len(region))
    require(states and len(states) >= int(times[-1] * 10), "Incomplete activity clock")
    frames = []
    for t in hits:
        j = bisect_left(times, t)
        f = min(
            range(max(0, j - 1), min(len(times), j + 1)),
            key=lambda i: abs(times[i] - t),
        )
        require(abs(times[f] - t) <= 1e-4, "Hit outside source clock")
        frames.append(f)
        center = int(times[f] * 10)
        for i in range(max(0, center - 8), min(len(states), center + 9)):
            states[i] = True
    marks = []
    previous = None
    for f, t in enumerate(times):
        active = states[min(int(t * 10), len(states) - 1)]
        if active != previous:
            marks.append({"frame": f, "kind": "live" if active else "dead"})
            previous = active
    marks.extend({"frame": f, "kind": "hit"} for f in frames)
    return sorted(marks, key=lambda m: m["frame"])


def freeze(root):
    """Use frozen paths only. Do not load any annotations."""
    from frame_score import peaks
    from impact_guard import plan
    from joint_eval import models_for
    from joint_frames import predict
    from quiet_intervals import load

    models = models_for("base", (801, 802))
    raw, first = load(root / "reference")
    linked, second = load(root / "1-link")
    signals = index(read_rows(root / "reference/combined/v5b-real/B/frames.jsonl"))
    guards = index(read_rows(root / "guarded.jsonl"))
    result = {}
    for k in KEYS:
        folder = root / k
        (ranked,) = read_rows(folder / "ranked.jsonl")
        (new,) = read_rows(folder / "pred/frames.jsonl")
        (calls,) = read_rows(folder / "hits.jsonl")
        meta = json.loads((root / "test" / f"{k}.json").read_text())
        for item in (raw[k], guards[k], calls):
            require(
                item["id"] == k and item["video_sha256"] == meta["video_sha256"],
                "Wrong clip",
            )
        require(raw[k]["frame_times_s"] == meta["times"], "Source clock mismatch")
        plans = plan(
            models,
            raw[k],
            linked[k],
            ranked,
            first[k],
            second[k],
            signals[k],
            new,
            guards[k]["stalled_s"],
        )
        _, activity = predict(models, raw[k])
        arms = {}
        for name, signal, policy in [
            ("original", signals[k], "original"),
            ("rev50", new, "padded"),
        ]:
            proposal = plans[policy]
            # The guard's internal anchors are Combined calls. Report the actual v5b hit outputs.
            arms[name] = {
                "id": k,
                "video_sha256": meta["video_sha256"],
                "duration_s": proposal["duration_s"],
                "hits_s": [t for t, _ in peaks(signal, 0, 0.55)],
                "remove_s": proposal["remove_s"],
            }
        hits = arms["rev50"]["hits_s"]
        require(hits == [e["time_s"] for e in calls["hits"]], "Contact export mismatch")
        marks = draft_marks(meta["times"], hits, activity["live"])
        result[k] = {"arms": arms, "marks": marks, "proxy_sha256": meta["proxy_sha256"]}
    with (root / "frozen.json").open("x") as f:
        json.dump({"version": VERSION, "clips": result}, f, allow_nan=False, indent=2)


def prepare(root):
    frozen = (root / "frozen.json").read_bytes()
    data = json.loads(frozen)
    digest = hashlib.sha256(frozen).hexdigest()
    require(
        data["version"] == VERSION and set(data["clips"]) == set(KEYS),
        "Wrong comparison",
    )
    clips, videos = blind_batch(root / "test")
    for k, clip in clips.items():
        record = data["clips"][k]
        meta = json.loads((root / "test" / f"{k}.json").read_text())
        require(
            meta["proxy_sha256"] == record["proxy_sha256"], "Unexpected review proxy"
        )
        for row in record["arms"].values():
            require(
                row["video_sha256"] == clip["video_sha256"] and row["id"] == k,
                "Wrong source",
            )
        clip["assisted"] = digest
    directory = root / "assisted"
    directory.mkdir(exist_ok=True)
    session = Session(directory, clips)
    if not session.path.exists():
        for k in KEYS:
            session.state["clips"][k]["marks"] = data["clips"][k]["marks"]
        session.save(session.state)
    return session, videos, data["clips"]


def score(root):
    session, _, records = prepare(root)
    require(
        all(session.reviews(session.state).values()), "Finish all three clips first"
    )
    session.save(session.state, export=True)
    truth = index(read_rows(session.directory / "marks.jsonl"))
    results = {"review": "model-assisted", "version": VERSION, "arms": {}}
    for name in ("original", "rev50"):
        report = evaluate({k: records[k]["arms"][name] for k in KEYS}, truth)
        for row in [report["total"], report["active_clips"], *report["clips"].values()]:
            n = row["hits"] + row["calls"]
            row["f1_100"] = 2 * row["matched_100"] / n if n else None
        results["arms"][name] = report
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "prepare", "score"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.root)
    elif args.action == "prepare":
        prepare(args.root)
    else:
        print(json.dumps(score(args.root), indent=2))
