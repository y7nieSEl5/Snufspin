"""Full-field tiled WASB rescans. Frame IDs choose work, never spatial coordinates."""

from pathlib import Path
import argparse
import hashlib
import json
import sys
import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from audit import cases, read
from transient import peaks


def load(upstream):
    src = upstream / "wasb/src"
    sys.path.insert(0, str(src))
    from models import build_model

    net = build_model({"model": OmegaConf.load(src / "configs/model/wasb.yaml")})
    weights = upstream / "fpfilter/pretrained_weights/wasb_tennis_best.pth.tar"
    net.load_state_dict(
        torch.load(weights, map_location="cpu", weights_only=True)["model_state_dict"]
    )
    return net.eval().cuda()


def grid(w, h):
    for width, n in ((1088, 2), (736, 3)):
        height = width * 9 // 16
        for y in np.linspace(0, h - height, n, dtype=int):
            for x in np.linspace(0, w - width, n, dtype=int):
                yield int(x), int(y), width, height


@torch.inference_mode()
def detect(model, images, boxes):
    batch = np.stack(
        [
            cv2.resize(frame[y : y + h, x : x + w], (512, 288))[:, :, ::-1]
            for x, y, w, h in boxes
            for frame in images
        ]
    )
    x = torch.from_numpy(batch).cuda().float() / 255
    x = (x - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor([0.229, 0.224, 0.225])
    x = x.permute(0, 3, 1, 2).reshape(-1, 9, 288, 512)
    hm = model(x)[0][:, 1].sigmoid()
    keep = (hm >= 0.05) & (hm == torch.nn.functional.max_pool2d(hm, 5, 1, 2))
    scores, pos = torch.where(keep, hm, 0.0).flatten(1).topk(6, dim=1)
    points = []
    for (x, y, w, h), ss, indices in zip(boxes, scores.tolist(), pos.tolist()):
        for s, i in zip(ss, indices):
            if s > 0:
                points.append(
                    [
                        x + (i % 512 + 0.5) * w / 512 - 0.5,
                        y + (i // 512 + 0.5) * h / 288 - 0.5,
                        s,
                    ]
                )
    return points


def merge(points):
    kept = []
    for x, y, p in sorted(points, key=lambda q: -q[2]):
        if all((a - x) ** 2 + (b - y) ** 2 > 7**2 for a, b, _ in kept):
            kept.append([x, y, p])
    return kept[:32]


def scan(k, video, ids, model, out):
    track = read(Path("data") / k / "views.json")["views"]["base"][0]
    digest = hashlib.sha256()
    with video.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    assert digest.hexdigest() == track["video_sha256"], k
    size = track["camera"]["image_size_px"]
    boxes = list(grid(*size))
    cap = cv2.VideoCapture(str(video))
    count = len(track["frame_times_s"])
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == count
    needed = {i + j for i in ids for j in range(-4, 5)}
    saved = {}
    for i in range(min(count, max(needed) + 1)):
        if not cap.grab():
            raise ValueError((k, i))
        if i in needed:
            ok, frame = cap.retrieve()
            assert ok and tuple(size) == frame.shape[1::-1]
            saved[i] = frame
    cap.release()
    result = {}
    for i in sorted(ids):
        if model is None:
            result[i] = (
                peaks([saved[i - 4], saved[i], saved[i + 4]])
                if i - 4 in saved and i + 4 in saved
                else []
            )
            continue
        points = []
        for step in (1, 2):
            if i - step in saved and i + step in saved:
                points.extend(
                    detect(model, [saved[i - step], saved[i], saved[i + step]], boxes)
                )
        result[i] = merge(points)
    (out / (k + ".json")).write_text(json.dumps(result))
    print(k, len(ids), sum(map(len, result.values())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "upstream", type=Path, nargs="?", help="Omit for native transient detection"
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    model = load(args.upstream) if args.upstream else None
    roots = read(Path("roots.json"))
    out = Path("tiles" if model is not None else "native")
    out.mkdir(exist_ok=True)
    clips = {}
    for name, rows in cases().items():
        clips.setdefault(name.split("-")[0], set()).update(
            int(r["frame"]) for r in rows
        )
    for k, ids in clips.items():
        scan(k, Path(roots[k[0]]).expanduser() / k / "clip.mp4", ids, model, out)
