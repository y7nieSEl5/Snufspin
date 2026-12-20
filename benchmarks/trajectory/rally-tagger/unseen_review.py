"""Review prefilled contact times and score frozen alternatives after completion."""

import argparse
import hashlib
import json
import webbrowser
from collections import Counter
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

from annotate import Handler, Session, require
from score import match_pairs

MODES = ("ball", "phase", "full", "timing", "sequence")


RECOVERY = ("toss", "multi", "combined")


def modes(frozen):
    """The prefilled arm is part of the frozen file, never a mutable session option."""
    ownership = any("ownership" in row for row in frozen.values())
    if ownership or any("flights" in row or "near_serve" in row for row in frozen.values()):
        all_modes = MODES + RECOVERY + (
            "refined", "rescan", "competitive", "near_serve", "flights"
        )
        if ownership:
            all_modes += ("ownership",)
        require(
            all(all(name in row for name in all_modes) for row in frozen.values()),
            "Incomplete flight comparison",
        )
        return all_modes
    if any("competitive" in row or "rescan" in row for row in frozen.values()):
        all_modes = MODES + RECOVERY + ("refined", "rescan", "competitive")
        require(
            all(all(name in row for name in all_modes) for row in frozen.values()),
            "Incomplete competitive comparison",
        )
        return all_modes
    if any("refined" in row for row in frozen.values()):
        require(
            all(
                all(name in row for name in (*RECOVERY, "refined"))
                for row in frozen.values()
            ),
            "Incomplete refinement comparison",
        )
        return MODES + RECOVERY + ("refined",)
    if any(name in row for row in frozen.values() for name in RECOVERY):
        require(
            all(all(name in row for name in RECOVERY) for row in frozen.values()),
            "Incomplete recovery comparison",
        )
        return MODES + RECOVERY
    return MODES


def prepare(root):
    data = (root / "frozen.json").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    frozen = json.loads(data)
    arms = modes(frozen)
    clips, videos, drafts = {}, {}, {}
    for key, record in frozen.items():
        require(key.isalnum() and key == record["id"], "Invalid clip id")
        path = root / "preview" / f"{key}.mp4"
        meta = json.loads(path.with_suffix(".json").read_text())
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        require(
            meta["id"] == key
            and checksum == record["proxy_sha256"] == meta["proxy_sha256"]
            and all(
                meta[field] == record[field]
                for field in ("source_sha256", "video_sha256")
            ),
            "Video mismatch",
        )
        t = np.asarray(meta["times"])
        require(
            len(t) > 1
            and t[0] == 0
            and np.all(np.isfinite(t))
            and np.all(np.diff(t) > 0),
            "Invalid clock",
        )
        for mode in arms:
            ts = np.array([p["time_s"] for p in record[mode]])
            require(
                np.all(np.diff(ts) > 0) and np.all((0 <= ts) & (ts <= t[-1] + 1e-4)),
                "Invalid calls",
            )
        frames = [int(np.argmin(abs(t - h["time_s"]))) for h in record[arms[-1]]]
        require(
            len(set(frames)) == len(frames)
            and all(
                abs(t[i] - h["time_s"]) <= 1e-4
                for i, h in zip(frames, record[arms[-1]], strict=True)
            ),
            "Predictions are off the camera clock",
        )
        drafts[key] = [{"kind": "hit", "frame": i} for i in frames]
        clips[key] = {
            "title": key.upper(),
            "times": meta["times"],
            "video_sha256": record["video_sha256"],
            "assisted": digest,
            "hits_only": True,
        }
        audio = root / "with_audio" / path.name
        if audio.exists():
            sidecar = json.loads(audio.with_suffix(".json").read_text())
            with audio.open("rb") as stream:
                require(
                    sidecar["proxy_sha256"] == checksum
                    and hashlib.file_digest(stream, "sha256").hexdigest()
                    == sidecar["sha256"],
                    "Wrong audio proxy",
                )
            path = audio
            clips[key]["audio"] = True
        videos[key] = path
    directory = root / "assisted"
    directory.mkdir(exist_ok=True)
    session = Session(directory, clips)
    if not session.path.exists():
        for key, marks in drafts.items():
            session.state["clips"][key]["marks"] = marks
        session.save(session.state)
    return session, videos, frozen


def evaluate(session, frozen):
    arms = modes(frozen)
    reviewed = session.reviews(session.state)
    require(all(reviewed.values()), "Finish all clips before scoring")
    # Clip-level reliability is separate from edits to individual marks.
    excluded = {}
    policy = session.directory.parent / "review-exclusions.json"
    if policy.exists():
        config = json.loads(policy.read_text())
        require(
            set(session.assistance.values()) == {config["prediction_sha256"]},
            "Exclusions refer to different predictions",
        )
        excluded = config["clips"]
        require(
            isinstance(excluded, dict) and excluded.keys() < reviewed.keys(),
            "Invalid excluded clips",
        )
        require(
            all(
                isinstance(reason, str) and reason.strip()
                for reason in excluded.values()
            ),
            "Missing exclusion reason",
        )
    report = {
        "review": "model-assisted hits only",
        "prefill": arms[-1],
        "revision": session.state["revision"],
        "prediction_sha256": session.assistance,
        "clips": {},
        "pooled": {mode: Counter() for mode in arms},
    }
    if excluded:
        report["excluded_clips"] = excluded
    for k, r in reviewed.items():
        if k in excluded:
            continue
        times = session.clips[k]["times"]
        approx = [
            times[m["frame"]]
            for m in r["events"]
            if m["kind"] == "hit" and m.get("uncertain")
        ]

        def valid(t, exclude=approx):
            return all(abs(t - u) > 0.1 for u in exclude)

        truth = [times[i] for i in r["hit_frames"] if valid(times[i])]
        stats = report["clips"][k] = {}
        for mode in arms:
            pred = [p["time_s"] for p in frozen[k][mode] if valid(p["time_s"])]
            matched = match_pairs(truth, pred, 0.1)
            counts = {
                "marks": len(truth),
                "calls": len(pred),
                "matched": len(matched),
                "unmatched": len(pred) - len(matched),
                "matched50": len(match_pairs(truth, pred, 0.05)),
                "unchanged_frame": sum(
                    abs(truth[i] - pred[j]) < 1e-4 for i, j in matched
                ),
                "excluded_marks": len(r["hit_frames"]) - len(truth),
            }
            stats[mode] = counts
            report["pooled"][mode].update(counts)
    for counts in report["pooled"].values():
        n = counts["matched"]
        for label, total in (
            ("precision", counts["calls"]),
            ("recall", counts["marks"]),
        ):
            counts[label] = n / total if total else None
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--port", type=int, default=8794)
    p.add_argument("--open", action="store_true")
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    session, videos, frozen = prepare(args.root)
    if args.score:
        print(json.dumps(evaluate(session, frozen), indent=2))
    else:
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.session, server.videos = session, videos
            url = f"http://127.0.0.1:{server.server_port}/"
            print(f"Hit review at {url}", flush=True)
            if args.open:
                webbrowser.open(url)
            server.serve_forever()
