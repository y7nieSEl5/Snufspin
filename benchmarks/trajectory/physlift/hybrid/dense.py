"""Label-blind, full-duration 2x2 WASB at temporal spacing two."""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import torch

from data import LIVE, ROOT, TAG, rows

DIR = dict(
    p=TAG / "tripod/batch",
    v=TAG / "validation",
    t=TAG / "activity-v6/sept-6c7f9ea",
    b=ROOT / "snufspin-batch.IGSiPz",
    c=ROOT / "snufspin-batch-c.ODlICf",
    d=ROOT / "snufspin-batch-d.lO4Ot9/raw",
    e=ROOT / "snufspin-batch-e.C9D1DZ/raw",
    u=ROOT / "snufspin-unseen.oyEUtm",
)


def streams():
    return {r["id"][:-5]: r for r in rows(LIVE / "live.jsonl") if r["id"].endswith("-base")}


def detect(model, key, row):
    from rescan import BOXES, components, infer
    from tiles import merge

    video = DIR[key[0]] / key / "clip.mp4"
    digest = hashlib.sha256()
    with video.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    assert digest.hexdigest() == row["video_sha256"]
    cap = cv2.VideoCapture(str(video))
    n = len(row["frame_times_s"])
    frames = [[] for _ in range(n)]
    ring = {}
    images = []
    jobs = []
    for i in range(n):
        ok, img = cap.read()
        assert ok and img.shape[:2] == (1088, 1920)
        ring[i % 5] = [
            cv2.resize(img[y : y + h, x : x + w], (512, 288))[:, :, ::-1]
            for x, y, w, h in BOXES[:4]
        ]
        if i < 4:
            continue
        for j in range(4):
            images.extend(ring[f % 5][j] for f in (i - 4, i - 2, i))
            jobs.append((i - 2, j))
        if len(jobs) >= 64 or i == n - 1:
            _, _, maps = infer(model, images, with_components=True)
            for (f, j), hm in zip(jobs, maps, strict=True):
                if hm is not None:
                    frames[f].extend(components(hm, BOXES[j])[0])
            images.clear()
            jobs.clear()
    assert not cap.grab()
    cap.release()
    frames = [merge(f) for f in frames]
    Path(key + ".tile").write_text(json.dumps(dict(video_sha256=digest.hexdigest(), blobs=frames)))
    print(key, n, sum(map(len, frames)), flush=True)


if __name__ == "__main__":
    from tiles import load

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net = (
        load(ROOT / "snufspin-tracker-benchmark/upstream")
        .half()
        .to(memory_format=torch.channels_last)
    )
    loads = [0] * 4
    for key, row in sorted(streams().items(), key=lambda kv: -len(kv[1]["frame_times_s"])):
        gpu = loads.index(min(loads))
        loads[gpu] += len(row["frame_times_s"])
        if gpu == int(sys.argv[1]):
            detect(net, key, row)
