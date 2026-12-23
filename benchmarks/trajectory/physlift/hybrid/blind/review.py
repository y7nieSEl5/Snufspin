"""Model-anonymous assisted review and post-export paired scoring."""

import argparse
import hashlib
import json
import statistics
import webbrowser
from bisect import bisect_left
from http.server import ThreadingHTTPServer
from pathlib import Path

from annotate import Handler, Session, require
from score import match_pairs

ARMS = ("hybrid", "live_play")


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def suggestions(first, second, times):
    # Collapse near-coincident calls symmetrically, preserving all unmatched calls.
    pairs = match_pairs(first, second, 0.100)
    used_first, used_second = {i for i, _ in pairs}, {j for _, j in pairs}
    candidates = [(first[i] + second[j]) / 2 for i, j in pairs]
    candidates.extend(v for i, v in enumerate(first) if i not in used_first)
    candidates.extend(v for j, v in enumerate(second) if j not in used_second)

    def nearest(t):
        i = bisect_left(times, t)
        return min(
            range(max(0, i - 1), min(len(times), i + 1)),
            key=lambda j: abs(times[j] - t),
        )

    return sorted(set(map(nearest, candidates)))


def prepare(root):
    pred = root / "sealed" / "predictions.json"
    commitment = (root / "sealed" / "predictions.sha256").read_text().split()[0]
    require(digest(pred) == commitment, "Frozen predictions changed")
    results = json.loads(pred.read_text())
    plan = json.loads((root / "plan.json").read_text())
    require(results.keys() == plan.keys(), "Wrong recordings")
    clips, videos, drafts = {}, {}, {}
    for key, item in results.items():
        video = root / "review" / (key + ".mp4")
        meta = json.loads(video.with_suffix(".json").read_text())
        times = meta["times"]
        require(
            meta["id"] == key
            and meta["source_sha256"] == plan[key]["sha256"]
            and meta["video_sha256"] == item["video_sha256"]
            and digest(video) == meta["proxy_sha256"],
            "Review media mismatch",
        )
        for arm in ARMS:
            require(
                all(0 <= t < times[-1] + 0.02 for t in item[arm]),
                "Invalid candidate time",
            )
        videos[key] = video
        clips[key] = {
            "title": key.upper(),
            "times": times,
            "video_sha256": item["video_sha256"],
            "assisted": commitment,
            "hits_only": True,
            "audio": meta.get("audio", False),
        }
        drafts[key] = [
            {"kind": "hit", "frame": i}
            for i in suggestions(item["hybrid"], item["live_play"], times)
        ]
    folder = root / "annotations"
    folder.mkdir(exist_ok=True)
    session = Session(folder, clips)
    if not session.path.exists():
        for key, marks in drafts.items():
            session.state["clips"][key]["marks"] = marks
        session.save(session.state)
    return session, videos, results


def stats(truth, calls):
    pairs = match_pairs(truth, calls, 0.1)
    return {i for i, _ in pairs}, [1000 * abs(truth[i] - calls[j]) for i, j in pairs]


def metrics(n, c, errors):
    h = len(errors)
    return {
        "hits": n,
        "calls": c,
        "matched": h,
        "missed": n - h,
        "extra": c - h,
        "precision": h / c if c else None,
        "recall": h / n if n else None,
        "f1": 2 * h / (n + c) if n + c else None,
        "median_matched_error_ms": statistics.median(errors) if h else None,
    }


def precise(t, uncertain):
    return all(abs(t - u) > 0.1 for u in uncertain)


def score(session, results):
    exported = session.directory / "reviewed.json"
    require(exported.exists(), "Complete both clips and export the review first")
    reviewed = json.loads(exported.read_text())
    require(reviewed.keys() == results.keys(), "Incomplete exported review")
    current = session.reviews(session.state)
    report = {
        "review": "Model-assisted, model identities hidden",
        "label_sha256": digest(exported),
        "clips": {},
    }
    totals = {arm: [0, 0, []] for arm in ARMS}
    for k, r in reviewed.items():
        require(
            r["assisted"] == session.assistance[k]
            and current[k] is not None
            and all(r[field] == v for field, v in current[k].items()),
            "Export the latest completed review",
        )
        times = session.clips[k]["times"]
        uncertain = [
            times[e["frame"]]
            for e in r["events"]
            if e["kind"] == "hit" and e.get("uncertain")
        ]
        truth = [times[i] for i in r["hit_frames"] if precise(times[i], uncertain)]
        clip = report["clips"][k] = {}
        matched = {}
        for arm in ARMS:
            calls = [t for t in results[k][arm] if precise(t, uncertain)]
            matched[arm], errors = stats(truth, calls)
            totals[arm][0] += len(truth)
            totals[arm][1] += len(calls)
            totals[arm][2].extend(errors)
            clip[arm] = metrics(len(truth), len(calls), errors)
        clip["paired_hits"] = {
            "both": len(matched["hybrid"] & matched["live_play"]),
            "hybrid_only": len(matched["hybrid"] - matched["live_play"]),
            "live_play_only": len(matched["live_play"] - matched["hybrid"]),
        }
    report["pooled"] = {arm: metrics(*total) for arm, total in totals.items()}
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--score", action="store_true")
    p.add_argument("--open", action="store_true")
    p.add_argument("--port", type=int, default=8799)
    args = p.parse_args()
    session, videos, results = prepare(args.root)
    if args.score:
        print(json.dumps(score(session, results), indent=2))
    else:
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.session, server.videos = session, videos
            url = f"http://127.0.0.1:{server.server_port}/"
            print(url, flush=True)
            if args.open:
                webbrowser.open(url)
            server.serve_forever()
