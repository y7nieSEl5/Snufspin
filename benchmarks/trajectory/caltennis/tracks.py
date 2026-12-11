"""Batch the pinned WASB Tennis model over selected real-video PTS windows."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import yaml

from snufspin.tracking import file_sha256
from snufspin.wasb import WEIGHTS_SHA256
from .sessions import ALL_SESSIONS, SESSIONS, video


def batches(path, start, duration, batch):
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 4])
    try:
        if not capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000):
            raise ValueError(f"cannot seek {path}")
        width, height = (int(capture.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        scale = 512 / width
        forward = np.array([[scale, 0., 0.], [0., scale, 144 - height * scale / 2]])
        inverse = cv2.invertAffineTransform(forward)
        frames, times = [], []
        while True:
            ok, image = capture.read()
            stamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not ok or stamp >= start + duration:
                break
            if not times and not frames and abs(stamp - start) > 0.10:
                raise ValueError(f"seek landed at {stamp} instead of {start}")
            frames.append(cv2.warpAffine(image, forward, (512, 288)))
            times.append(stamp)
            if len(frames) == batch + 2:
                yield np.stack(frames), times, inverse
                frames, times = frames[-2:], times[-2:]
        if len(frames) > 2:
            yield np.stack(frames), times, inverse
    finally:
        capture.release()


def detections(logits, inverse):
    # Transfer the positive mask as sparse points. Connectivity, thresholds and
    # heatmap-weighted centroids follow the WASB TrackNetV2 postprocessor.
    heatmaps = logits.float().sigmoid().flatten(0, 1)
    indices = (heatmaps > 0.5).nonzero()
    scores = heatmaps[tuple(indices.T)].cpu().numpy()
    indices = indices.cpu().numpy()
    cuts = np.searchsorted(indices[:, 0], np.arange(len(heatmaps) + 1))
    for start, end in zip(cuts[:-1], cuts[1:]):
        candidates = []
        if end > start:
            y, x = indices[start:end, 1:].T
            weight = scores[start:end]
            x0, y0 = x.min(), y.min()
            mask = np.zeros((y.max() - y0 + 1, x.max() - x0 + 1), np.uint8)
            mask[y-y0, x-x0] = 1
            count, labels = cv2.connectedComponents(mask)
            for component in range(1, count):
                active = labels[y-y0, x-x0] == component
                w = weight[active]
                center = np.array([x[active] @ w, y[active] @ w]) / w.sum()
                candidates.append(dict(xy=inverse[:, :2] @ center + inverse[:, 2], score=w.sum()))
        yield candidates


class Config(dict):
    # The upstream HRNet constructor expects both attribute and keyed access.
    __getattr__ = dict.__getitem__


def config(values):
    if isinstance(values, dict):
        return Config({key: config(value) for key, value in values.items()})
    return values


def load_model(assets):
    src = assets / "WASB-SBDT/src"
    sys.path[:0] = [str(src / "models"), str(src / "trackers")]
    from hrnet import HRNet
    from online import OnlineTracker
    weights = assets / "wasb_tennis_best.pth.tar"
    if file_sha256(weights) != WEIGHTS_SHA256:
        raise ValueError("expected the pinned WASB Tennis weights")
    model = HRNet(config(yaml.safe_load((src / "configs/model/wasb.yaml").read_text())))
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model_state_dict"])
    if not hasattr(np, "Inf"):
        np.Inf = np.inf
    return model.eval().to("cuda", memory_format=torch.channels_last), OnlineTracker


@torch.inference_mode()
def track(model, tracker, source):
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")
    pending = defaultdict(list)
    rows = []

    def emit(stamp):
        result = tracker.update(pending.pop(stamp, []))
        xy = (result["x"], result["y"]) if result["visi"] else (np.nan, np.nan)
        rows.append((stamp, *xy))

    with ThreadPoolExecutor(1) as decoder:
        upcoming = decoder.submit(next, source, None)
        while (current := upcoming.result()) is not None:
            upcoming = decoder.submit(next, source, None)
            images, times, inverse = current
            rgb = torch.from_numpy(images).cuda().flip(-1).float() / 255
            inputs = (rgb - mean) / std
            windows = torch.cat((inputs[:-2], inputs[1:-1], inputs[2:]), dim=-1)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(windows.permute(0, 3, 1, 2))[0]
            for index, candidates in enumerate(detections(logits, inverse)):
                window, offset = divmod(index, 3)
                pending[times[window + offset]].extend(candidates)
                if offset == 2:
                    emit(times[window])
    for stamp in sorted(pending):
        emit(stamp)
    values = np.array(rows)
    if len(rows) < 3 or not np.all(np.diff(values[:, 0]) > 0):
        raise ValueError("missing or non-monotone decoded PTS")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("side", choices=("W", "E"))
    parser.add_argument("--days", nargs="+", choices=ALL_SESSIONS, default=list(SESSIONS))
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--assets", type=Path, default=Path("data/wasb"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    model, tracker = load_model(args.assets)
    args.output.mkdir(parents=True, exist_ok=True)
    for day in args.days:
        path = video(args.dataset, day, args.side)
        _, offset, starts = ALL_SESSIONS[day]
        for start in starts:
            out = args.output / f"{day}{args.side}-{start}-90.npy"
            if out.exists():
                continue
            t0 = start + (offset if args.side == "E" else 0)
            values = track(model, tracker({"tracker": {"max_disp": 300}}),
                           batches(path, t0, 90, args.batch))
            if abs(values[-1, 0] - t0 - 90) > 0.1:
                raise ValueError(f"short decode of {path} at {t0}")
            with out.with_suffix(".part").open("wb") as stream:
                np.save(stream, values)
            out.with_suffix(".part").replace(out)
            print(out.name, len(values), np.isfinite(values[:, 1]).sum(), flush=True)


if __name__ == "__main__":
    main()
