"""Fit only on earlier recordings and reproduce the previous hit selector by date."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import contact_timing
from contact_sequence import candidates, predict, select, support, swings
from contact_timing import additions, load_timing, proposals
from phase_model import continuous
from score import index, read_rows
from sequence_eval import train, valid
from stroke_net import save
from timing_replay import score
from train_contact_timing import EARLY, dense_reports, ensemble, examples

GROUPS = {"tripod": ["p2", "p3"], "validation": ["v4", "v5"], "september": ["t1", "t2", "t3"]}
TOOLS = Path(contact_timing.__file__).parent


def earlier_segments(root, row):
    folder = root.parents[1] / ("rally-" + row["suite"])
    session = json.loads((folder / "labels/session.json").read_text())
    k = row["key"]
    if session["videos"][k] != row["track"]["video_sha256"]:
        raise ValueError("Wrong source")
    events = session["clips"][k]["marks"]
    clock = row["track"]["frame_times_s"]
    if sorted(clock[x["frame"]] for x in events if x["kind"] == "hit") != row["truth"]:
        raise ValueError("Review has changed")
    states = sorted((clock[x["frame"]], x["kind"]) for x in events if x["kind"] in ("live", "dead"))
    live = []
    for (s, kind), (e, _) in zip(states, states[1:] + [(clock[-1] + 0.01, "dead")]):
        if kind != "live":
            continue
        for a, b in row["unknown_s"]:
            if s <= a < b <= e:
                live.append([s, a])
                s = b
        live.append([s, e])
    return live


def dataset(root):
    with gzip.open(root / "dev-rev50-176.json.gz") as f:
        dev = json.load(f)
    for r in dev:
        r["items"] = candidates(r["track"], r["frame"])
    refs = index(read_rows(root / "assisted/marks.jsonl"))
    digest = hashlib.sha256((root / "frozen.json").read_bytes()).hexdigest()
    pose = index(
        r for name in ("elevated", "tripod") for r in read_rows(root / f"tracks/{name}-zoom.jsonl")
    )
    dense = dense_reports(root, EARLY)
    for r in dev:
        k = r["key"]
        if k not in EARLY:
            continue
        r["live_s"] = earlier_segments(root, r)
        r["track"] = dict(r["track"], id=k)
        r["frame"] = dict(r["frame"], id=k)
        r.update(dense=dense[k], pose=pose[k])
    rows = {r["key"]: r for r in dev if r["key"] in EARLY}
    if set(refs) != set(GROUPS["september"]):
        raise ValueError("Incomplete review")
    for k, ref in refs.items():
        base = root / "tracks" / k
        (tr,) = read_rows(base / "contact-input.jsonl")
        (frame,) = read_rows(base / "pred/frames.jsonl")
        (players,) = read_rows(root / f"tracks/{k}-players.jsonl")
        (report,) = read_rows(root / f"attributes/dense/{k}-pose.jsonl")
        if (
            not ref["complete"]
            or ref["assisted"] != digest
            or ref["video_sha256"] != tr["video_sha256"]
            or ref["unknown_s"]
            or ref["approx_s"]
        ):
            raise ValueError("September inputs changed")
        rows[k] = dict(
            ref,
            track=tr,
            frame=frame,
            pose=players,
            dense=report,
            items=candidates(tr, frame),
            suite="september",
            key=k,
            truth=ref["hits_s"],
        )
    return dev, rows


def prepare(root, dest):
    dev, rows = dataset(root)
    expected = json.loads((TOOLS / "timing-results.json").read_text())
    for group, keys in GROUPS.items():
        path = dest / (group + ".npz")
        if group == "september":
            net = load_timing(TOOLS / "timing-ensemble.npz")
            context = json.loads((root / "context/context-model.json").read_text())
        else:
            if not path.exists():
                save(ensemble(examples(root, [k for k in EARLY if k not in keys])), path)
            net = load_timing(path)
            context = train([r for r in dev if r["suite"] != group])
        for k in keys:
            r = rows[k]
            tr = r["track"]
            ratings = support(predict(r["items"], context), swings(r["pose"], tr))
            base = select(ratings)
            add = additions(proposals(ratings, tr, r["dense"], net))
            calls = sorted(base + add)
            control = expected["september" if group == "september" else "development"]["clips"][k][
                "timing"
            ]
            metrics = score(r["truth"], [t for t, _ in calls if valid(r, t)], r["live_s"])
            if any(metrics[key] != value for key, value in control.items()):
                raise ValueError("Baseline differs")
            print(k, metrics, flush=True)
            np.savez_compressed(
                dest / f"{k}-scan.npz",
                motion=continuous(tr, r["dense"], net),
                calls=calls,
                video_sha256=tr["video_sha256"],
                times=tr["frame_times_s"],
            )


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
