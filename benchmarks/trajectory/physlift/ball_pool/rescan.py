"""Cache per-tile WASB peaks for paired inference and clutter checks."""

import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from audit import cases, read
from tiles import grid, load

ROI = [(480, 120, 960, 540), (0, 476, 1088, 612), (832, 476, 1088, 612)]
BOXES = list(grid(1920, 1088)) + ROI
FULL = ("d1", "d2", "d4", "e1")


def windows(k, ts, refs):
    specs = []
    for name, rows in cases().items():
        if not name.startswith(k + "-"):
            continue
        specs.append(
            dict(
                key=name,
                ids=[int(r["frame"]) for r in rows],
                center=int(rows[0]["contact"]),
                miss=True,
            )
        )
    occupied = {i for s in specs for i in s["ids"]}
    r = refs[k]
    marks = r["truth"] + r["approx_s"]
    rng = np.random.default_rng(517)
    for j in rng.permutation(len(ts)):
        if len([s for s in specs if not s["miss"]]) >= 4 * sum(
            s["miss"] for s in specs
        ):
            break
        ids = np.flatnonzero(abs(ts - ts[j]) <= 0.20).tolist()
        if ts[j] < 0.25 or ts[j] > ts[-1] - 0.25 or occupied.intersection(ids):
            continue
        if min(abs(ts[j] - t) for t in marks) < 0.55:
            continue
        if any(a - 0.3 <= ts[j] <= b + 0.3 for a, b in r["unknown_s"]):
            continue
        occupied.update(ids)
        specs.append(dict(key=f"{k}@{j}", ids=ids, center=int(j), miss=False))
    return specs


@torch.inference_mode()
def infer(net, images, with_components=False):
    a = torch.from_numpy(np.stack(images)).cuda().float() / 255
    x = (a - a.new_tensor([0.485, 0.456, 0.406])) / a.new_tensor([0.229, 0.224, 0.225])
    x = (
        x.permute(0, 3, 1, 2)
        .reshape(-1, 9, 288, 512)
        .half()
        .contiguous(memory_format=torch.channels_last)
    )
    h = net(x)[0][:, 1].float().sigmoid()
    keep = (h >= 0.05) & (h == torch.nn.functional.max_pool2d(h, 5, 1, 2))
    val, ix = torch.where(keep, h, 0.0).flatten(1).topk(6, dim=1)
    if not with_components:
        return val.tolist(), ix.tolist()
    active = val[:, 0] > 0.5
    maps = iter(h[active].cpu().numpy())
    return (
        val.tolist(),
        ix.tolist(),
        [next(maps) if flag else None for flag in active.tolist()],
    )


def components(hm, box):
    """WASB Tennis weighted components in native coordinates, plus peak memberships."""
    if hm is None:
        return [], None
    x, y, w, h = box
    n, labels = cv2.connectedComponents((hm > 0.5).astype(np.uint8), connectivity=8)
    blobs = []
    for label in range(1, n):
        ys, xs = np.where(labels == label)
        weights = hm[ys, xs]
        mass = float(weights.sum())
        u = float(xs @ weights) / mass
        v = float(ys @ weights) / mass
        blobs.append(
            [x + (u + 0.5) * w / 512 - 0.5, y + (v + 0.5) * h / 288 - 0.5, mass]
        )
    return blobs, labels


def repeat(left, change, right):
    # Relative contrast protects still cameras with low absolute differences.
    return change < 0.65 and change < 0.45 * min(left, right)


def run(k, net, windows_only, field, fast):
    raw = Path(read(Path("roots.json"))[k[0]]).expanduser() / k
    video = raw / "clip.mp4"
    tr = (
        read(raw / "contact.jsonl")
        if k in FULL
        else read(Path("data") / k / "views.json")["views"]["base"][0]
    )
    ts = np.array(tr["frame_times_s"])
    with video.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    assert digest.hexdigest() == tr["video_sha256"]
    specs = windows(k, ts, read(Path("meta.json"))["refs"])
    sample = {i for s in specs for i in s["ids"]}
    cap = cv2.VideoCapture(str(video))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(ts)
    cache = {}
    jobs = []
    records = {}
    blobs = {}
    memberships = {}
    cost = 0
    reps = list(range(len(ts)))
    elapsed = 0
    prev = None
    diffs = np.full(len(ts), np.inf)

    def flush():
        nonlocal cost, elapsed
        if not jobs:
            return
        t = time.monotonic()
        images = [cache[f][j] for i, l, r, j, mode in jobs for f in (l, i, r)]
        scores, idx, maps = infer(net, images, with_components=True)
        for (i, l, r, j, mode), ss, ii, hm in zip(jobs, scores, idx, maps, strict=True):
            x, y, w, h = BOXES[j]
            pts = [
                [
                    x + (p % 512 + 0.5) * w / 512 - 0.5,
                    y + (p // 512 + 0.5) * h / 288 - 0.5,
                    s,
                ]
                for s, p in zip(ss, ii)
                if s >= 0.05
            ]
            records.setdefault(i, {}).setdefault(mode, {})[j] = pts
            if hm is not None:
                cc, labels = components(hm, BOXES[j])
                blobs.setdefault(i, {}).setdefault(mode, {})[j] = cc
                memberships.setdefault(i, {}).setdefault(mode, {})[j] = [
                    int(labels.flat[p]) for p, s in zip(ii, ss) if s >= 0.05
                ]
        cost += len(jobs)
        elapsed += time.monotonic() - t
        jobs.clear()

    def enqueue(i, l, r, mode, tiles):
        for j in tiles:
            jobs.append((i, l, r, j, mode))
            if len(jobs) >= 24:
                flush()

    start = time.monotonic()
    extra = {i + d for i in sample for d in range(-6, 7)}
    for i in range(len(ts)):
        if not cap.grab():
            raise ValueError(i)
        if (windows_only or k not in FULL) and i not in extra:
            prev = None
            continue
        ok, img = cap.retrieve()
        assert ok and img.shape[:2] == (1088, 1920)
        small = cv2.resize(img, (240, 136), interpolation=cv2.INTER_AREA)
        delta = 99 if prev is None else float(cv2.absdiff(small, prev).mean())
        diffs[i] = delta
        prev = small
        # Collapse near repeats once. Never skip a second consecutive exposure.
        if i >= 3 and repeat(*diffs[i - 2 : i + 1]) and reps[i - 2] == i - 2:
            reps[i - 1] = i - 2
        cache[i] = {
            j: cv2.resize(img[y : y + h, x : x + w], (512, 288))[:, :, ::-1]
            for j, (x, y, w, h) in enumerate(BOXES)
            if (j < 4 if fast else (i in extra or (j < 13) == field))
        }
        if fast:
            if i >= 4:
                enqueue(i - 2, i - 4, i, "2", range(4))
            if i % 48 == 0:
                flush()
                cache = {f: c for f, c in cache.items() if f >= i - 6}
            continue
        if i >= 2 and ((k in FULL and not windows_only) or i - 1 in sample):
            enqueue(
                i - 1,
                i - 2,
                i,
                "1",
                range(16) if i - 1 in sample else range(13) if field else range(13, 16),
            )
        if i >= 4 and i - 2 in sample:
            enqueue(i - 2, i - 4, i, "2", range(16))
        if i >= 5 and i - 3 in sample and reps[i - 3] == i - 3:
            m = i - 3
            l = reps[m - 1]
            r = m + 1 if reps[m + 1] != m else m + 2
            if l != m - 1 or r != m + 1:
                enqueue(m, l, r, "unique", range(16))
        if i - 1 in sample and reps[i - 1] != i - 1 and i - 2 not in sample and i >= 4:
            enqueue(i - 2, reps[i - 3], i, "unique", range(16))
        if i % 48 == 0:
            flush()
            cache = {f: c for f, c in cache.items() if f >= i - 6}
    flush()
    cap.release()
    result = dict(
        ts=ts.tolist(),
        specs=specs,
        records=records,
        components=blobs,
        memberships=memberships,
        reps=reps,
        cost=cost,
        forward=elapsed,
        total=time.monotonic() - start,
        sha=tr["video_sha256"],
    )
    Path(
        k
        + (
            ".fast"
            if fast
            else ".windows"
            if windows_only
            else ".field"
            if field
            else ""
        )
        + ".json"
    ).write_text(json.dumps(result))
    print(
        k,
        len(ts),
        len(specs),
        cost,
        elapsed,
        result["total"],
        sum(reps[i] != i for i in sample),
        flush=True,
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    model = (
        load(Path.home() / "Projects/snufspin-tracker-benchmark/upstream")
        .half()
        .to(memory_format=torch.channels_last)
    )
    for k in sys.argv[1:]:
        if not k.startswith("--"):
            run(
                k,
                model,
                "--windows" in sys.argv,
                "--field" in sys.argv,
                "--fast" in sys.argv,
            )
