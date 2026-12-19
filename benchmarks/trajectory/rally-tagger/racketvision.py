"""Frozen RacketVision candidate extraction for offline detector comparisons."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

SHA256 = "00d707b9db7a49561c411e4765956e79bcd7c7e20c7a0a535073440b3e972342"
SIZE = (512, 288)


class HistoryBuffer:
    """Ignore MMEngine training statistics while loading the published checkpoint."""


def ignore_stat(obj, name):
    if name not in ("min", "max", "mean", "current"):
        raise ValueError(name)
    return None


def state(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected checkpoint")
    allowed = [
        (HistoryBuffer, "mmengine.logging.history_buffer.HistoryBuffer"),
        (ignore_stat, "builtins.getattr"),
        (np.core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
        (np.core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.ndarray, np.dtype, type(np.dtype("float64")), type(np.dtype("float32")),
        type(np.dtype("int64")),
    ]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)["state_dict"]


def candidates(hm, sx, sy):
    strong, weak = [], []
    if hm.max() >= 0.1:
        yy, xx = np.nonzero((hm >= 0.1) & (hm <= 0.5) &
                            (hm == cv2.dilate(hm, np.ones((5, 5), np.uint8))))
        weak = [[float(x * sx), float(y * sy), float(hm[y, x])] for y, x in zip(yy, xx)]
        contours, _ = cv2.findContours((hm > 0.5).astype("uint8"), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        boxes = sorted(map(cv2.boundingRect, contours), key=lambda b: -b[2] * b[3])
        for x, y, w, h in boxes:
            box = hm[y:y+h, x:x+w]
            strong.append([int((x + w / 2) * sx), int((y + h / 2) * sy), float(box[box > 0.5].sum())])
    return strong, weak


@torch.inference_mode()
def detect(model, video, crop=None):
    cap = cv2.VideoCapture(str(video))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    selected = set(np.linspace(0, count - 1, min(count, 121), dtype=int))
    images, bg = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if crop:
            left, top, right, bottom = crop
            frame = frame[top:bottom, left:right].copy()
        if len(images) in selected:
            bg.append(frame)
        images.append(cv2.resize(frame, SIZE))
    cap.release()
    if len(images) != count or not count:
        raise ValueError((video, len(images), count))
    h, w = bg[0].shape[:2]
    median = np.median(np.stack(bg), axis=0, overwrite_input=True).astype(np.uint8)
    del bg
    data = torch.as_tensor(np.stack([cv2.resize(median, SIZE), *images]), device="cuda")
    del images
    data = data.permute(0, 3, 1, 2).float().div_(255)
    blobs, weak = [], []
    # UBall supervision uses the final input frame as the output timestamp.
    for i in range(0, count, 24):
        idx = torch.arange(i, min(count, i + 24), device="cuda")
        ids = (idx[:, None] + torch.arange(-3, 1, device="cuda")).clamp_min(0) + 1
        batch = torch.cat((data[:1].expand(len(idx), -1, -1, -1), data[ids].flatten(1, 2)), 1)
        with torch.amp.autocast("cuda"):
            pred, _, _ = model(frames=batch)
        for hm in pred[:, 0].float().cpu().numpy():
            strong, faint = candidates(hm, w / SIZE[0], h / SIZE[1])
            if crop:
                for xys in strong + faint:
                    xys[0] += left
                    xys[1] += top
            blobs.append(strong)
            weak.append(faint)
    return dict(video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                width=w, height=h, crop=crop, blobs=blobs, weak=weak)


if __name__ == "__main__":
    from rv_model import TrackNet

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--crops", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    model = TrackNet(15, 4, mixup=True, last_only=True)
    model.load_state_dict(state(args.weights), strict=True)
    model.eval().cuda()
    args.output.mkdir(exist_ok=True, parents=True)
    for path in args.videos:
        name = path.parent.name if path.stem == "clip" else path.stem
        source = json.loads((args.crops / name / "zoom.json").read_text()) if args.crops else None
        result = detect(model, path, source["crop"] if source else None)
        if source and source["video_sha256"] != result["video_sha256"]:
            raise ValueError("Wrong crop source")
        print(name, len(result["blobs"]), sum(map(bool, result["blobs"])), flush=True)
        with (args.output / (name + ".json")).open("x") as f:
            json.dump(result, f, allow_nan=False)
