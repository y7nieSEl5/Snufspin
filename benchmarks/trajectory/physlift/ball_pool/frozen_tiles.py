"""Replay D competitive and E1 flight-bank endpoints with weighted WASB components."""

from pathlib import Path
import json
import sys
import numpy as np
import competitive_hits
import contact_refinement
import court_contacts
import court_paths
import flight_bank
import near_serve
import reacquire
import serve_toss
from lens import Lens
from audit import read
from tile_mass import additions
from benchmarks.trajectory.physlift.motion_events import match_pairs

P = Path.home() / "Projects"
C = P / "snufspin-contacttrace.XME139"
ROOTS = read(Path("roots.json"))
GRIDS = {"two": range(4), "three": range(4, 13), "field": range(13), "fast": range(4)}
ARMS = (
    ("control", "roi", "gap", "roi15", "roi25", "gap15")
    if len(sys.argv) < 4
    else (
        "control",
        "two",
        "three",
        "field",
        "fast",
        "two15",
        "three15",
        "field25",
        "fast05",
        "fast15",
        "fast25",
    )
)


if sys.argv[3:] == ["clutter"]:
    ARMS = ("control", "peak15", "peak25", "peak50", "roi50", "roi")


def batch(k):
    return Path(ROOTS[k[0]]).expanduser().parent


def folder(k):
    return C / ("rally-independent-03" if k.startswith("d") else "rally-independent-04")


def index(path, k):
    return {
        r["id"].split("-")[0]: dict(r, id=k)
        for r in map(json.loads, path.open())
        if r["id"].endswith("-" + k)
    }


def inputs(k, arm):
    raw = batch(k) / "raw" / k
    tr = read(raw / "contact.jsonl")
    pose = read(raw / f"{k}-30.jsonl")
    lens = Lens.from_calibration(read(raw / "cal.json"), tr["camera"]["image_size_px"])
    a, z, w = [read(raw / (x + ".json")) for x in ("candidates", "zoom", "peaks")]
    if arm != "control":
        floor = int(arm[-2:]) / 100 if arm[-2:].isdigit() else None
        source = arm[:-2] if floor is not None else arm
        suffix = ".fast" if source == "fast" else ".field" if source in GRIDS else ""
        d = read(Path(k + suffix + ".json"))
        assert d["sha"] == tr["video_sha256"] and tr["frame_times_s"] == d["ts"]
        for i, b in enumerate(z["blobs"]):
            if source == "gap" and a["blobs"][i]:
                continue
            b.extend(
                additions(
                    d,
                    str(i),
                    "2" if source == "fast" else "1",
                    GRIDS.get(source, range(13, 16)),
                    b,
                    floor,
                    raw_scores=source == "peak",
                )
            )
    return tr, pose, lens, a, z, w


def prepare(k):
    old = index(batch(k) / f"batch{k[0]}.jsonl", k)
    with open(k + ".runs.jsonl", "w") as f:
        for arm in ARMS:
            tr, pose, lens, a, z, w = inputs(k, arm)
            views = reacquire.views(tr, a, w, z, pose, lens)
            views["far"] = court_paths.build_view(tr, a, w, pose, z, lens)
            for name in ("far", "both", "motion"):
                row = views[name]
                if arm == "control":
                    coords = lambda x: [
                        [s["time_s"], *s["pixel"]] for s in x["samples"]
                    ]
                    np.testing.assert_allclose(
                        coords(old[name]), coords(row), atol=1e-7, rtol=0
                    )
                print(json.dumps(dict(row, id=f"{arm}-{name}-{k}")), file=f)


def evaluate(k):
    old = index(batch(k) / f"batch{k[0]}.jsonl", k)
    frames = index(batch(k) / f"batch{k[0]}" / "frames.jsonl", k)
    changed = {r["id"]: r for r in map(json.loads, open(k + ".runs.jsonl"))}
    new = {r["id"]: r for r in map(json.loads, open(k + ".frames/frames.jsonl"))}
    frozen = read(folder(k) / "frozen.json")[k]
    truth = read(Path("meta.json"))["refs"][k]["truth"]
    nets = court_contacts.models()
    result = {}
    for arm in ARMS:
        tr, pose, lens, a, z, w = inputs(k, arm)
        assert tr["samples"] == old["base"]["samples"]

        def view(name):
            tag = f"{arm}-{name}-{k}"
            if tag in new:
                return dict(changed[tag], id=k), dict(new[tag], id=k)
            return old[name], frames[name]

        calls = [(q["time_s"], q["score"]) for q in frozen["sequence"]]
        base, _ = serve_toss.correct(tr, frames["base"], calls)
        views = {n: view(n) for n in ("multi", "far")}
        evidence = court_contacts.recover(tr, base, views, pose, nets, view("restart"))
        best, _ = court_contacts.additions(base, evidence)
        refined, _ = contact_refinement.apply(
            best, contact_refinement.propose(tr, best, views, pose, nets)
        )
        prior = dict(
            id=k,
            video_sha256=tr["video_sha256"],
            hits=[dict(time_s=t, score=p) for t, p in refined],
        )
        out = competitive_hits.detect(
            tr, frames["base"], prior, *view("both"), [a, z], pose, view("motion"), lens
        )
        stages = dict(refined=[t for t, _ in refined], competitive=out["hits_s"])
        if k == "e1":
            nxt = near_serve.extend(tr, out, [a, z, w], pose, lens)
            stages["near"] = nxt["hits_s"]
            with np.load(folder(k) / "raw" / k / f"{k}-pixels.npz") as px:
                out = flight_bank.detect(tr, nxt, [a, z, w], pose, lens, dict(px))
        times = out["hits_s"]
        if arm == "control":
            expected = [
                r["time_s"] for r in frozen["flights" if k == "e1" else "competitive"]
            ]
            np.testing.assert_allclose(times, expected, atol=1e-5, rtol=0)
        pairs = match_pairs(truth, times)
        item = dict(
            stages=stages,
            matches=len(pairs),
            extra=len(times) - len(pairs),
            hits=times,
            missed=sorted(set(truth) - {t for t, u in pairs}),
            unmatched=sorted(set(times) - {u for t, u in pairs}),
        )
        print(k, arm, item["matches"], item["extra"], item["missed"], flush=True)
        result[arm] = item
    Path(k + ".events.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    (prepare if sys.argv[1] == "prepare" else evaluate)(sys.argv[2])
