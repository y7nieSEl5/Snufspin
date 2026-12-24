"""Fill missing far-court caches with a stride-one centered WASB crop."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from rescan import components, infer
from tiles import load

from dense import DIR, ROOT, streams
from proposals import project


def crop(k, cam):
    d = DIR[k[0]] / k
    if k.startswith("u"):
        left, _, right, bottom = json.loads((d / (k + "-30.jsonl")).read_bytes())["distant_crop"]
    else:
        # Tripod and validation cameras have pinhole images with no lens distortion.
        far = 23.77 if cam["position_m"][0] < 0 else 0
        xy, _ = project(cam, [[far, y, z] for y in (-2, 13) for z in (0, 2)])
        width = int(np.clip(np.ptp(xy[:, 0]) * 1.3, 736, 1408))
        left = int(np.clip(xy[:, 0].mean() - width / 2, 0, 1920 - width))
        right = left + width
        bottom = int(xy[:, 1].max() + width * 0.25)
    w = right - left
    h = round(w * 9 / 16)
    return left, max(0, min(1088 - h, bottom - h)), w, h


def scan(net, k, r):
    d = DIR[k[0]] / k
    box = crop(k, r["camera"])
    x, y, w, h = box
    # Same absolute video path and digest verified by dense.detect.
    cap = cv2.VideoCapture(str(d / "clip.mp4"))
    n = len(r["frame_times_s"])
    out = [[] for _ in range(n)]
    recent = []
    pending = []
    for i in range(n):
        ok, img = cap.read()
        assert ok
        recent.append(cv2.resize(img[y : y + h, x : x + w], (512, 288))[:, :, ::-1])
        if i < 2:
            continue
        pending.extend(recent)
        recent.pop(0)
        if len(pending) >= 192 or i == n - 1:
            _, _, maps = infer(net, pending, with_components=True)
            for j, m in enumerate(maps, i - len(maps)):
                if m is not None:
                    out[j] = components(m, box)[0]
            pending.clear()
    assert not cap.grab()
    cap.release()
    Path(k + ".zoom").write_text(
        json.dumps(dict(video_sha256=r["video_sha256"], blobs=out, crop=box))
    )
    print(k, n, sum(map(len, out)), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    net = (
        load(ROOT / "snufspin-tracker-benchmark/upstream")
        .half()
        .to(memory_format=torch.channels_last)
    )
    loads = [0] * 4
    for k, r in sorted(streams().items(), key=lambda item: -len(item[1]["frame_times_s"])):
        if (DIR[k[0]] / k / "zoom.json").exists():
            continue
        j = loads.index(min(loads))
        loads[j] += len(r["frame_times_s"])
        if j == int(sys.argv[1]):
            scan(net, k, r)
