"""Replay frozen ball and pose selectors on RallyArb amateur measurements."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from phase_contacts import infer
from score import index, match_pairs, read_rows

AMATEUR = ("felix", "clay_am_40s", "clay_am2_40s", "grass_am_40s")


def camera(f):
    # No camera intrinsics in the release. Use the same nominal end view for every clip.
    c, s = np.cos(0.1), np.sin(0.1)
    return {
        "image_size_px": [1920, 1080],
        "position_m": [-6, 5.485, 1.8],
        "world_to_camera": [[0, -1, 0], [-s, 0, -c], [c, 0, -s]],
        "principal_px": [959.5, 539.5],
        "focal_px": [f, f],
    }


def pose(row, cut):
    frame = {key: [{"visible": False}] for key in ["near", "far"]}
    for j, p in enumerate(row):
        box = p["box"]
        side = j if len(row) == 2 else int(box[3] < cut)
        frame[["near", "far"][side]] = [
            {
                "visible": True,
                "track_id": side + 1,
                "box_xyxy_px": box,
                "edge_clipped": min(box[0], box[1], 1920 - box[2], 1080 - box[3]) < 2,
                "keypoints": [
                    [*xy, score]
                    for xy, score in zip(p["kps_xy"], p["kps_conf"], strict=True)
                ],
            }
        ]
    return frame


def write(path, rows):
    with path.open("x") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)


def prepare(folder, dest):
    dest.mkdir()
    tracks = []
    for k in AMATEUR:
        f = folder / (k + "_event.json")
        d = json.loads(f.read_text())
        identity = {"id": k, "video_sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
        rows = d["players_per_frame"]
        times = np.arange(len(rows)) / d["fps"]
        samples = [
            {"time_s": t, "pixel": xy}
            for t, xy, real in zip(
                times, d["kalman_centers"], d["kalman_is_real"], strict=True
            )
            if real and xy is not None and 0 <= xy[0] < 1920 and 0 <= xy[1] < 1080
        ]
        tracks.append(dict(**identity, frame_times_s=times.tolist(), samples=samples))
        cut = np.median(
            [[p["box"][3] for p in row] for row in rows if len(row) == 2], axis=0
        ).mean()
        for hz in [10, 30]:
            ids = np.unique(times.searchsorted(np.arange(0, times[-1], 1 / hz)))
            write(
                dest / f"{k}-{hz}.jsonl",
                [
                    dict(
                        **identity,
                        timestamps_s=times[ids].tolist(),
                        frames=[pose(rows[i], cut) for i in ids],
                    )
                ],
            )
        print(k, len(samples), len(times))
    for focal in (1500, 1100, 1900):
        write(
            dest / f"input-{focal}.jsonl",
            [dict(tr, camera=camera(focal)) for tr in tracks],
        )


def predict(base, frames, folder, out):
    signals = index(read_rows(Path(frames)))
    context = json.loads(Path("context-model.json").read_text())
    rows = []
    for tr in read_rows(Path(base)):
        k = tr["id"]
        sparse, dense = [next(read_rows(folder / f"{k}-{n}.jsonl")) for n in [10, 30]]
        modes = {"ball": {}, "phase": {"players": sparse, "dense": dense}}
        kw = modes["phase"].copy()
        for mode in ("timing", "sequence"):
            modes[mode] = dict(kw, refinement=mode)
        result = {"id": k, "video_sha256": tr["video_sha256"]}
        for mode, opts in modes.items():
            result[mode] = [
                {"time_s": t, "score": p}
                for t, p in infer(tr, signals[k], context, **opts)
            ]
        rows.append(result)
        print(k, [len(result[m]) for m in modes])
    write(out, rows)


def score(gt, pred, observation_times, include_far):
    fps = gt["fps"]
    assert gt["frame_offset"] == 0
    events = [
        e
        for e in gt["events"]
        if e["label"] == "H" and e.get("tag") in [None, "serve", "far"]
    ]
    t = [e["frame"] / fps for e in events]
    b = [
        e["frame"] / fps
        for e in gt["events"]
        if e["label"] == "B" and e.get("tag") is None
    ]
    valid = {j for j, e in enumerate(events) if include_far or e.get("tag") != "far"}

    def pairs(dt):
        return dict(match_pairs(t, pred, dt))

    m = pairs(0.1)
    correct = m.keys() & valid
    extra = set(range(len(pred))) - set(m.values())
    r = Counter(
        marks=len(valid),
        matched=len(correct),
        unmatched=len(extra),
        matched50=len(pairs(0.05).keys() & valid),
        ignored=len(m) - len(correct),
        near_bounce=sum(any(abs(pred[i] - a) <= 0.1 for a in b) for i in extra),
    )
    for j in valid:
        e = events[j]
        support = sum(abs(u - t[j]) <= 0.1 for u in observation_times)
        bucket = "sparse" if support < 2 else "supported"
        timed = any(abs(u - t[j]) <= 0.2 for u in pred)
        if j not in correct:
            r["miss_within_200ms"] += int(timed)
        for group in [
            bucket,
            e.get("player") or "unknown",
            "serve" if e.get("tag") == "serve" else "rally",
        ]:
            r[group] += 1
            r[group + "_matched"] += int(j in correct)
    return r


def measure():
    out = {}
    hashes = dict(
        line.split()[::-1] for line in Path("arb/frozen.txt").read_text().splitlines()
    )
    for f in (1500, 1100, 1900):
        tracks = index(read_rows(Path(f"arb/input-{f}.jsonl")))
        path = Path(f"arb/calls-{f}.jsonl")
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[str(path)]:
            raise ValueError("Changed predictions")
        preds = index(read_rows(path))
        for include_far in (False, True):
            section = out[str(f) + ("_all" if include_far else "")] = {}
            for method in ["ball", "phase", "timing", "sequence"]:
                stats = {}
                for k in AMATEUR:
                    gt = json.loads(
                        Path(f"rallyarb/data/gt/{k}.events_gt.json").read_text()
                    )
                    assert preds[k]["video_sha256"] == tracks[k]["video_sha256"]
                    stats[k] = score(
                        gt,
                        [p["time_s"] for p in preds[k][method]],
                        [p["time_s"] for p in tracks[k]["samples"]],
                        include_far,
                    )
                pool = Counter()
                for row in stats.values():
                    pool.update(row)
                stats["pooled"] = pool
                section[method] = stats
                print(f, include_far, method, dict(pool))
    Path("arb/results.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "predict", "score"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(Path("rallyarb/data/fixtures"), Path("arb"))
    elif args.action == "predict":
        import torch

        torch.set_num_threads(1)
        with Path("arb/frozen.txt").open("x") as stream:
            for f in (1500, 1100, 1900):
                path = Path(f"arb/calls-{f}.jsonl")
                predict(
                    f"arb/input-{f}.jsonl", f"arb/frames-{f}.jsonl", Path("arb"), path
                )
                print(hashlib.sha256(path.read_bytes()).hexdigest(), path, file=stream)
    else:
        measure()
