"""Run the released RGB spotters on the frozen E2E-Spot frame cache."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
        return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, allow_nan=False) + "\n")


def load_model(build, checkpoint):
    # The released state dict replaces the full model including its backbone.
    create = timm.create_model
    with patch.object(timm, "create_model", lambda name, pretrained: create(name, pretrained=False)):
        model = build()
    model.load(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model


def deed(source, cache, name, model_dir, output, rows):
    from dataset.frame import ActionSpotVideoDataset
    from model.model import TDEEDModel
    from util.dataset import load_classes
    from util import eval as upstream

    variant = "Tennis_" + name
    config = source / "config" / "Tennis" / (variant + ".json")
    checkpoint = model_dir / "checkpoint_best.pt"
    args = SimpleNamespace(**json.loads(config.read_text()))
    classes = load_classes(str(source / "data" / "tennis" / "class.txt"))
    model = load_model(lambda: TDEEDModel(args=args), checkpoint)
    split = output / "videos.json"
    frames = output / "frames"
    frames.mkdir(exist_ok=True)
    copied = []
    for row in rows:
        clip, n = row["video"], row["num_frames"]
        (frames / clip).mkdir(exist_ok=True)
        for i in range(n):
            link = frames / clip / f"frame{i}.jpg"
            target = cache / "frames" / clip / f"{i:06d}.jpg"
            if not target.is_file():
                raise ValueError(f"Missing RGB frame {target}")
            if not link.exists():
                link.symlink_to(target)
        copied.append(dict(row, video=f"{clip}_0_{n}"))
    write(split, copied)
    dataset = ActionSpotVideoDataset(classes, str(split), str(frames), args.modality, args.clip_len,
                                     overlap_len=(args.clip_len // 4) * 3, stride=1, dataset="tennis")

    captured = {}

    class Done(Exception):
        pass

    # Stop at the native prediction export. Its usual next step computes
    # class-wise mAP on the annotated broadcast split.
    process = upstream.process_frame_predictions

    def capture(data, labels, predictions, **kwargs):
        if any(s.min() <= 0 for _, s in predictions.values()):
            raise ValueError("T-DEED did not cover the full clip")
        _, _, native, ranked, probabilities = process(data, labels, predictions, **kwargs)
        captured.update(native=native, score=probabilities,
                        validation_nms=upstream.non_maximum_supression(
                            ranked, window=upstream.WINDOWS_T[0], threshold=.10),
                        test_nms=upstream.non_maximum_supression(
                            ranked, window=upstream.WINDOWS_T[0], threshold=.01))
        raise Done

    with patch.object(upstream, "process_frame_predictions", capture), \
            patch.object(upstream, "DataLoader",
                         lambda ds, **options: DataLoader(ds, **dict(options, num_workers=2))):
        try:
            upstream.evaluate(model, dataset, "PILOT", classes, test=True, augment=True)
        except Done:
            pass
    def clip_name(key):
        return key.rsplit("_", 2)[0]
    for v in ("native", "validation_nms", "test_nms"):
        for row in captured[v]:
            row["video"] = clip_name(row["video"])
    return (captured["native"], {clip_name(k): v for k, v in captured["score"].items()},
            {"validation-nms": captured["validation_nms"], "test-nms": captured["test_nms"]},
            checkpoint, config, 2)


def f3ed(source, cache, model_dir, output, rows):
    from dataset.frame_process import ActionSeqVideoDataset
    from train_f3set_f3ed import F3Set
    from util.dataset import load_classes
    from util.eval import non_maximum_suppression_np

    config = model_dir / "config.json"
    args = SimpleNamespace(**json.loads(config.read_text()))
    milestones = json.loads((model_dir / "loss.json").read_text())
    epoch = max(milestones, key=lambda row: row["val_edit"])["epoch"]
    checkpoint = model_dir / f"checkpoint_{epoch:03d}.pt"
    if args.dataset != "f3set-tennis" or not args.use_ctx:
        raise ValueError("Expected the released context-enabled F3ED Tennis checkpoint")
    classes = load_classes(str(source / "data" / args.dataset / "elements.txt"))
    model = load_model(lambda: F3Set(len(classes), args.feature_arch, args.temporal_arch,
                        clip_len=args.clip_len, step=args.stride, window=args.window,
                        use_ctx=args.use_ctx, multi_gpu=args.gpu_parallel), checkpoint)
    split = output / "videos.json"
    write(split, rows)
    dataset = ActionSeqVideoDataset(classes, str(split), str(cache / "frames"), args.clip_len,
                                    overlap_len=args.clip_len // 2, crop_dim=args.crop_dim,
                                    stride=args.stride)
    acc = {key: (np.zeros((n, 2), np.float32), np.zeros((n, len(classes)), np.float32),
                 np.zeros(n, np.int32)) for key, n, _ in dataset.videos}
    for clip in DataLoader(dataset, num_workers=2, pin_memory=True, batch_size=4):
        _, coarse, fine = model.predict(clip["frame"], clip["hand"])
        for i, (name, start) in enumerate(zip(clip["video"], clip["start"].tolist())):
            coarse_i, fine_i, support = acc[name]
            left = max(0, start)
            right = min(len(support), start + len(coarse[i]))
            valid = slice(left - start, right - start)
            coarse_i[left:right] += coarse[i][valid]
            fine_i[left:right] += fine[i][valid]
            support[left:right] += 1
    scores = {}
    native = []
    for name, n, fps in dataset.videos:
        coarse, fine, support = acc[name]
        if support.min() <= 0:
            raise ValueError(f"Uncovered F3ED frames in {name}")
        coarse /= support[:, None]
        fine /= support[:, None]
        scores[name] = coarse.tolist()
        # Same foreground and serve/return/stroke group as the upstream evaluator.
        hit_rows = np.flatnonzero(non_maximum_suppression_np(coarse, 5).argmax(axis=1))
        kinds = ("serve", "return", "stroke")
        cols = [classes[k] - 1 for k in kinds]
        native.append(dict(video=name, fps=fps, events=[
            dict(frame=int(i), label=kinds[fine[i, cols].argmax()], score=float(coarse[i, 1]))
            for i in hit_rows]))
    return native, scores, None, checkpoint, config, 2 * args.stride


def run(method, source, cache, model_dir, output):
    import sys
    sys.path.insert(0, str(source))
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    rows = json.loads((cache / "videos.json").read_text())
    if any(r["events"] for r in rows):
        raise ValueError("The inference manifest must omit annotation")
    if method == "f3ed":
        native, scores, extra, ckpt, config, step = f3ed(source, cache, model_dir, output, rows)
    else:
        name = method.removeprefix("deed-")
        native, scores, extra, ckpt, config, step = deed(source, cache, name, model_dir, output, rows)
    write(output / "native.json", native)
    for name, export in (extra or {}).items():
        write(output / (name + ".json"), export)
    with gzip.open(output / "scores.json.gz", "wt") as stream:
        json.dump(scores, stream, allow_nan=False)
    write(output / "input.json", dict(source_step=step, checkpoint_sha256=digest(ckpt),
                                     config_sha256=digest(config), config=json.loads(config.read_text()),
                                     torch=torch.__version__, timm=timm.__version__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("deed-big", "deed-small", "f3ed"))
    for name in ("source", "cache", "model_dir", "output"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    run(**vars(parser.parse_args()))
