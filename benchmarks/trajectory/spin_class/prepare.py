"""Export observation-only classifier inputs and separate shot-level labels."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from benchmarks.trajectory.export_shot_model import COURT_OFFSET

# Operational three-way definition, fixed before scoring; about 477 RPM.
FLAT_RAD_S = 50.
CLASSES = ["backspin", "flat", "topspin"]


def line(stream, record):
    stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")


def ad(examples, shots, output):
    labels = {}
    with shots.open() as source:
        for row in map(json.loads, source):
            if row.get("spin_rad_s") is not None:
                top = row["spin_rad_s"][0]
                labels[row["id"]] = (row["split"], int(top >= -FLAT_RAD_S) + int(top > FLAT_RAD_S))
    for split in ("train", "validation", "test"):
        with (examples / f"{split}-observations.jsonl").open() as obs, (
            output / f"{split}-inputs.jsonl").open("w") as inputs, (
            output / f"{split}-labels.jsonl").open("w") as truth:
            for r in map(json.loads, obs):
                if r["id"] not in labels or not r["detections"]:
                    continue
                label_split, category = labels[r["id"]]
                if label_split != split:
                    raise ValueError("physical-shot split mismatch")
                key = f"{r['id']}@{r['region']}"
                mark = r["marks"]["jitter"]
                end = r["detections"][-1]["time_s"]
                post = [dict(time_s=d["time_s"], pixel=d["pixel"]) for d in r["outgoing"]["clean"]
                        if max(mark["time_s"], end) < d["time_s"] <= mark["time_s"] + .15]
                # The archived incoming clock already ends before physical impact.
                shot = dict(camera=r["camera"], duration_s=max(end, mark["time_s"]),
                            detections=r["detections"], bounce=mark, outgoing_detections=post)
                line(inputs, {"id": key, "input": shot})
                line(truth, dict(id=key, group=r["id"], category=category))


def ace(root, output):
    """Export independent marked and automatic inputs for the real labeled shots."""
    from benchmarks.trajectory.export_wasb_shot import automatic_split
    from snufspin.calibration import Camera, Intrinsics
    from collections import Counter
    counts = Counter()
    with ExitStack() as stack:
        def stream(name):
            return stack.enter_context((output / name).open("w"))
        inputs, truth = stream("ace-inputs.jsonl"), stream("ace-labels.jsonl")
        auto_inputs, auto_truth = stream("ace-auto-inputs.jsonl"), stream("ace-auto-labels.jsonl")
        for folder in sorted((root / "data").glob("trajectory_*")):
            counts["total"] += 1
            classes = np.unique(np.load(folder / "spin_class.npy"))
            if len(classes) != 1 or classes[0] not in (1, 2):
                counts["unknown_label"] += 1
                continue
            times = np.load(folder / "times.npy")
            t = times - times[0]
            raw = np.load(folder / "r_img.npy")
            ext = np.load(folder / "Mext.npy")[:3]
            k = np.load(folder / "Mint.npy")[:3, :3]
            size = 2 * k[:2, 2]
            rot = ext[:, :3]
            camera = dict(position_m=(-rot.T @ ext[:, 3] + COURT_OFFSET).tolist(),
                          world_to_camera=rot.tolist(), focal_px=np.diag(k)[:2].tolist(),
                          principal_px=k[:2, 2].tolist(), image_size_px=size.tolist())
            visible = (raw[:, 2] > 0) & np.all((raw[:, :2] >= 0) & (raw[:, :2] < size), axis=1)
            info = json.loads((folder / "info.json").read_text())
            label = dict(id=folder.name, group=info["game"], category=2 if classes[0] == 1 else 0)
            calibrated = Camera(Intrinsics(k), rot, ext[:, 3] - rot @ COURT_OFFSET)
            track = dict(timestamps_s=t, width=int(size[0]), height=int(size[1]))
            by_frame = {i: dict(x_px=raw[i, 0], y_px=raw[i, 1]) for i in np.flatnonzero(visible)}
            incoming, outgoing, event, end, _ = automatic_split(track, calibrated, by_frame, 0, len(t)-1)
            auto = dict(camera=camera, duration_s=event["time_s"] if event else float(t[end]),
                        detections=incoming, outgoing_detections=outgoing, bounce=event)
            line(auto_inputs, dict(id=folder.name, input=auto))
            line(auto_truth, label)
            hits = np.load(folder / "hits.npy").ravel()
            hits = hits[(hits > times[0]) & (hits <= times[-1])]
            if not len(hits):
                counts["no_in_range_mark"] += 1
                continue
            mark = float(min(hits) - times[0])

            def obs(mask):
                return [dict(time_s=float(s), pixel=p[:2].tolist()) for s,p in zip(t[mask], raw[mask])]
            sigma = float(np.median(np.diff(t))) / 2
            shot = dict(duration_s=mark, camera=camera, bounce=dict(time_s=mark, sigma_s=sigma),
                        detections=obs(visible & (t < mark - 1e-7)),
                        outgoing_detections=obs(visible & (t > mark + 1e-7) & (t <= mark + .150)))
            line(inputs, dict(id=folder.name, input=shot))
            line(truth, label)
            counts["included"] += 1
    print(dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    modes = parser.add_subparsers(dest="mode", required=True)
    a = modes.add_parser("ad")
    a.add_argument("examples", type=Path)
    a.add_argument("shots", type=Path)
    modes.add_parser("ace").add_argument("root", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "ad":
        ad(args.examples, args.shots, args.output)
    else:
        ace(args.root, args.output)
