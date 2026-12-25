"""Offline, video-only crop features for hit candidates."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch


def read(path):
    return json.loads(path.read_bytes())


def sources(root, key):
    group = key[0]
    if group in "ptv":
        base = root / "physics-hit-replay"
        with (base / f"pairs/tracks/{key}.jsonl").open() as f:
            row = json.loads(next(f))
        assert row["id"] == "both-" + key
        pose = read(base / f"restart/{key}-pose.json")
        folder = {
            "p": "rally-tripod/tripod",
            "t": "rally-september/test",
            "v": "rally-validation/validation",
        }
        video = root / folder[group] / (key + ".mp4")
        info = read(video.with_suffix(".json"))
    else:
        base = root / (
            "rally-unseen-dec18"
            if group == "u"
            else f"rally-independent-0{'bcde'.index(group) + 1}"
        )
        folder = (base / "review" if group == "c" else base) / "raw" / key
        row = read(folder / "contact.jsonl")
        pose = read(folder / f"{key}-30.jsonl")
        info = read(folder / "info.json")
        video = base / f"preview/{key}.mp4" if group == "e" else folder / "clip.mp4"
    assert row["video_sha256"] == pose["video_sha256"] == info["video_sha256"]
    return row, pose, video, info


def nearest(clock, t):
    j = np.searchsorted(clock, t).clip(1, len(clock) - 1)
    return j - (np.abs(clock[j - 1] - t) < np.abs(clock[j] - t))


def locate(row, pose, times):
    """Associate the closest visible player in units of body height."""
    clock = np.array(pose["timestamps_s"])
    obs = np.array([[s["time_s"], *s["pixel"]] for s in row["samples"]]).reshape(-1, 3)
    for t in times:
        ball = obs[np.abs(obs[:, 0] - t) <= 0.085]
        j = nearest(clock, t)
        frame = pose["frames"][j]
        best, player = np.inf, None
        for p in frame["near"] + frame["far"]:
            if not p["visible"] or not len(ball) or abs(clock[j] - t) > 0.08:
                continue
            l, top, r, b = p["box_xyxy_px"]
            h = max(b - top, 1)
            center = np.array([(l + r) / 2, top + 0.4 * h])
            distance = np.linalg.norm(ball[:, 1:] - center, axis=1) / h + 5 * abs(
                ball[:, 0] - t
            )
            i = distance.argmin()
            if distance[i] < min(2.0, best):
                best = distance[i]
                player = center, h, ball[i, 1:], p["x_m"]
        yield player


def crops(row, pose, video, times):
    clock = np.array(row["frame_times_s"])
    indices = nearest(clock, times[:, None] + np.arange(-3, 4) * 0.05)
    cap = cv2.VideoCapture(str(video))
    assert cap.isOpened() and int(cap.get(7)) == len(clock), (
        video,
        cap.get(7),
        len(clock),
    )
    scale = np.array([cap.get(3), cap.get(4)]) / row["camera"]["image_size_px"]
    images = np.zeros((len(times), 7, 2, 80, 80, 3), np.uint8)
    requests = {}
    for i, player in enumerate(locate(row, pose, times)):
        if player is None:
            continue
        center, h, ball, _ = player
        for j, index in enumerate(indices[i]):
            for k, (point, size) in enumerate(((center, 2 * h), (ball, h))):
                step = size * scale / 80
                transform = np.column_stack([np.diag(step), point * scale - 40 * step])
                requests.setdefault(index, []).append((i, j, k, transform))
    for index in range(max(requests, default=-1) + 1):
        if not cap.grab():
            raise ValueError(f"{video}: missing frame {index}")
        if index in requests:
            ok, frame = cap.retrieve()
            assert ok
            for i, j, k, m in requests[index]:
                images[i, j, k] = cv2.warpAffine(
                    frame, m, (80, 80), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
                )[:, :, ::-1]
    cap.release()
    return images


@torch.inference_mode()
def embed(model, images):
    out = []
    for batch in torch.from_numpy(images.reshape(-1, 80, 80, 3)).split(64):
        x = (batch.float() / 255 - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor(
            [0.229, 0.224, 0.225]
        )
        out.append(model(x.permute(0, 3, 1, 2)).cpu().numpy())
    return np.concatenate(out).reshape(*images.shape[:3], -1)


def encoder():
    model = torch.hub.load(
        str(Path(torch.hub.get_dir()) / "facebookresearch_dino_main"),
        "dino_vits8",
        source="local",
        pretrained=False,
    )
    model.load_state_dict(
        torch.load(
            Path(torch.hub.get_dir()) / "checkpoints/dino_deitsmall8_pretrain.pth",
            map_location="cpu",
            weights_only=True,
        )
    )
    return model.eval()


if __name__ == "__main__":
    import sys

    root, dest = map(Path, sys.argv[1:])
    dest.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(5)
    model = encoder()
    for key, (_, peaks) in read(
        root / "hand-toss-net-01/frozen-model/oof-peaks.json"
    ).items():
        path = dest / (key + ".npz")
        if path.exists():
            continue
        row, pose, video, info = sources(root, key)
        with video.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        assert sha in (info["video_sha256"], info["proxy_sha256"]), (key, sha)
        times = np.array([t for t, p in peaks if p >= 0.4])
        print(key, len(times), flush=True)
        images = crops(row, pose, video, times)
        np.savez(
            path,
            times=times,
            features=embed(model, images),
            sha=sha,
            valid=images.any(axis=(1, 2, 3, 4, 5)),
        )
