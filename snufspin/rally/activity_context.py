from pathlib import Path

import numpy as np

from .data import nearest


def activity(pose, grid):
    times = np.asarray(pose["timestamps_s"])
    features = np.zeros((len(times), 2, 8), np.float32)
    history = {}
    for i, (frame, t) in enumerate(zip(pose["frames"], times, strict=True)):
        for p in frame["near"] + frame["far"]:
            if not p["visible"] or p["x_m"] is None:
                continue
            side = int(p["x_m"] > 11.885)
            xy = np.array([p["x_m"], p["y_m"]])
            l, top, r, b = p["box_xyxy_px"]
            h = max(b - top, 1)
            joints = np.array(p["keypoints"])
            shoulders, hips = joints[5:7], joints[11:13]
            upright = 0
            if min(shoulders[:, 2].min(), hips[:, 2].min()) >= 0.35:
                torso = hips[:, :2].mean(0) - shoulders[:, :2].mean(0)
                upright = torso[1] / max(np.linalg.norm(torso), 1)
            wrist = (joints[9:11, :2] - shoulders[:, :2]) / h
            valid = np.minimum(joints[9:11, 2], shoulders[:, 2]) >= 0.35
            slot = history.setdefault((side, p["track_id"]), [])
            if slot and t - slot[-1][0] > 0.08:
                slot.clear()
            while slot and t - slot[0][0] > 0.24:
                slot.pop(0)
            speed = foot = excursion = 0
            for stamp, point, past, mask in slot:
                gap = t - stamp
                usable = valid & mask
                delta = np.linalg.norm(past[usable] - wrist[usable], axis=1).max(initial=0)
                excursion = max(excursion, delta)
                if 0.045 <= gap <= 0.095:
                    speed = max(speed, delta / gap)
                    foot = max(foot, np.linalg.norm(point - xy) / gap)
            slot.append((t, xy, wrist, valid))
            row = [
                1,
                min(foot / 8, 1),
                min((r - l) / h, 2),
                upright,
                valid.any(),
                min(speed / 8, 1),
                np.linalg.norm(wrist[valid], axis=1).max(initial=0),
                min(excursion, 2),
            ]
            # Preserve the strongest swing in doubles.
            if not features[i, side, 0] or row[5] > features[i, side, 5]:
                features[i, side] = row
    j = nearest(times, grid)
    features = features[j]
    features[abs(times[j] - grid) > 0.045] = 0
    return np.column_stack(
        [features.reshape(-1, 16), features[:, :, 0].min(1), features[:, :, 1].min(1)]
    )


def save(key, live, offset, pose=None):
    fields = dict(live=live, offset=offset)
    if pose is not None:
        fields["activity"] = pose
    folder = Path("context")
    folder.mkdir(exist_ok=True)
    np.savez(folder / key, **fields)
