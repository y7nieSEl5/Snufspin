import cv2
import numpy as np
import torch

from .tiles import grid

ROI = [(480, 120, 960, 540), (0, 476, 1088, 612), (832, 476, 1088, 612)]

BOXES = list(grid(1920, 1088)) + ROI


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
        blobs.append([x + (u + 0.5) * w / 512 - 0.5, y + (v + 0.5) * h / 288 - 0.5, mass])
    return blobs, labels
