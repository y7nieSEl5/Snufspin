"""Optional offline temporal model for hitter, playing hand and stroke."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from stroke_motion import torso

# COCO shoulders, elbows, wrists, hips. Last token is the observed ball.
JOINTS = (5, 6, 7, 8, 9, 10, 11, 12)
WIDTH = 21
CHANNELS = 27


def mirror(x):
    """Reflect lateral offsets and swap anatomical left/right, preserving time."""
    z = x.reshape(*x.shape[:-1], 9, 3)[..., [1, 0, 3, 2, 5, 4, 7, 6, 8], :].clone()
    z[..., 0] *= -1
    return z.reshape_as(x)


def arm_inputs(x):
    x = x.reshape(-1, 9, 3)

    def features(side):
        arm = []
        for j in (2 + side, 4 + side):
            coords = x[:, j, :2]
            mask = x[:, j, 2] > 0
            # Points expressed relative to the torso. Magnitudes are mirror-invariant.
            for indices in [
                np.arange(len(x)),
                np.arange(len(x) // 2),
                np.arange(len(x) // 2, len(x)),
            ]:
                q = coords[indices]
                good = mask[indices]
                if good.sum() < 2:
                    arm.extend([0] * 9)
                    continue
                v = np.linalg.norm(np.diff(q, axis=0), axis=1)[good[1:] & good[:-1]]
                length = np.linalg.norm(q[good], axis=1)
                arm.extend(
                    [
                        *q[good].std(0),
                        *np.quantile(q[good, 1], [0.1, 0.9]),
                        length.mean(),
                        length.max(),
                        good.mean(),
                        v.mean() if len(v) else 0,
                        v.max() if len(v) else 0,
                    ]
                )
            both = mask & (x[:, 8, 2] > 0)
            distance = np.linalg.norm(x[both, 8, :2] - coords[both] / 3, axis=1)
            arm.extend(np.quantile(distance, [0, 0.25, 0.5]) if len(distance) else [0] * 3)
        return np.array(arm)

    return features(1) - features(0)


class SwingNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("arm_weights", torch.zeros(60))
        self.layers = nn.Sequential(
            nn.Conv1d(CHANNELS, 32, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 32, 5, padding=2),
            nn.GELU(),
            nn.Dropout1d(0.15),
            nn.Conv1d(32, 24, 3, padding=2, dilation=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(3),
            nn.Flatten(),
            nn.Linear(72, 3),
        )

    def forward(self, x):
        a, b = self.layers(torch.cat((x, mirror(x))).transpose(1, 2)).chunk(2)
        # Hitter identity is unchanged by mirroring. Hand logits change sign.
        # The two stroke logits correspond to right/left canonical orientations.
        return torch.stack(
            ((a[:, 0] + b[:, 0]) / 2, (a[:, 1] - b[:, 1]) / 2, a[:, 2], b[:, 2]), dim=1
        )


def save(model, path):
    with Path(path).open("xb") as f:
        np.savez_compressed(
            f, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
        )


def load(path):
    model = SwingNet()
    with np.load(path, allow_pickle=False) as params:
        model.load_state_dict({k: torch.from_numpy(params[k]) for k in params.files})
    return model.eval()


def nearest(clock, t):
    i = clock.searchsorted(t)
    return min(
        (j for j in (i - 1, i) if 0 <= j < len(clock)),
        key=lambda j: abs(clock[j] - t),
        default=None,
    )


def sequences(track, report, times, pad=0):
    if any(track[k] != report[k] for k in ("id", "video_sha256")):
        raise ValueError("Wrong pose source")
    clock = np.array(report["timestamps_s"])
    frames = np.array(track["frame_times_s"])
    ix = np.searchsorted(frames, clock - 1e-4)
    if (
        len(clock) != len(report["frames"])
        or not np.isfinite(clock).all()
        or np.any(np.diff(clock) <= 0)
        or np.any(ix >= len(frames))
        or not np.allclose(frames[ix], clock, atol=1e-4, rtol=0)
    ):
        raise ValueError("Wrong pose clock")
    cx = track["camera"]["position_m"][0]
    if 0 <= cx <= 23.77:
        raise ValueError("Expected an end-court camera")
    close = "near" if cx < 0 else "far"
    samples = track["samples"]
    bt = np.array([s["time_s"] for s in samples])
    if np.any(np.diff(bt) <= 0):
        raise ValueError("Unordered observations")
    rows = []
    for i, t in enumerate(times):
        people = {}
        length = WIDTH + 2 * pad
        for j in range(length):
            u = t + (j - length // 2) / 30
            a = nearest(clock, u)
            if a is None or abs(clock[a] - u) > 0.025:
                continue
            b = nearest(bt, clock[a])
            for slot in ("near", "far"):
                sign = 1 if slot == close else -1
                for person in report["frames"][a][slot]:
                    z = torso(person)
                    if not z:
                        continue
                    center, h, _ = z
                    key = person["track_id"], "near" if sign == 1 else "far"
                    if key not in people:
                        people[key] = np.zeros((length, 9, 3), np.float32)
                    arr = people[key][j]
                    joints = np.asarray(person["keypoints"])[list(JOINTS)]
                    ok = joints[:, 2] >= 0.35
                    arr[:8, :2][ok] = np.clip((joints[ok, :2] - center) * [sign, -1] / h, -1, 1) * 3
                    arr[:8, 2] = ok
                    if b is not None and abs(bt[b] - clock[a]) <= 0.026:
                        arr[8, :2] = np.clip((samples[b]["pixel"] - center) * [sign, -1] / h, -2, 2)
                        arr[8, 2] = 1
        for (player, side), arr in people.items():
            if np.count_nonzero(arr[:, 4:6, 2].any(1)) >= 4:
                rows.append((i, player, side, arr.reshape(length, CHANNELS)))
    return rows


def decode(rows, predictions, n, hands=None):
    """Pool playing hand across an individual slot in this clip, then choose stroke."""
    hands = hands or {}
    if not hands.keys() <= {r[1] for r in rows} or not set(hands.values()) <= {"left", "right"}:
        raise ValueError("Unknown player or hand")
    groups = defaultdict(list)
    for (i, p, side, _), score in zip(rows, predictions, strict=True):
        groups[i].append((p, side, score))
    players = defaultdict(list)
    chosen = {}
    for i, options in groups.items():
        options.sort(key=lambda r: -r[2][0])
        p, side, z = options[0]
        if z[0] < 0.65 or (len(options) > 1 and z[0] - options[1][2][0] < 0.15):
            continue
        players[p].append(float(z[1]))
        chosen[i] = (p, side, z)
    profiles = {}
    for p, scores in players.items():
        right = float(np.mean(scores))
        hand = hands.get(p)
        if not hand and len(scores) >= 3 and abs(right - 0.5) >= 0.055:
            hand = "right" if right > 0.5 else "left"
        profiles[p] = {"hand": hand, "right_score": right, "contacts": len(scores)}
    result = [None] * n
    for i, (p, side, z) in chosen.items():
        hand = profiles[p]["hand"]
        fore = float(z[2 if hand == "right" else 3]) if hand else None
        label = None
        if fore is not None and abs(fore - 0.5) >= 0.2:
            label = "forehand" if fore > 0.5 else "backhand"
        result[i] = {
            "track_id": p,
            "side": side,
            "hand": hand,
            "stroke": label,
            "hitter_score": float(z[0]),
            "forehand_score": fore,
        }
    return result, profiles


@torch.inference_mode()
def infer(model, rows, n, hands=None):
    if not rows:
        return decode([], [], n, hands)
    x = torch.from_numpy(np.stack([r[3] for r in rows]))
    blank = x.clone()
    blank[:, :, -3:] = 0
    z, body = model(torch.cat((x, blank))).chunk(2)
    # Compete on the logit scale. Two strongly positive sigmoid outputs
    # can hide a large difference between a player and their opponent.
    grouped = defaultdict(list)
    for j, r in enumerate(rows):
        grouped[r[0]].append(j)
    scores = torch.sigmoid(z)
    for ids in grouped.values():
        # Drop the ball on a second pass. Require the same player to have
        # support from the motion alone, including when one player is occluded.
        values = torch.stack((z[ids, 0], body[ids, 0]))
        relative = torch.cat((values, torch.zeros(2, 1)), dim=1).softmax(1)
        scores[ids, 0] = relative[:, :-1].amin(0)
    arm = torch.tensor(np.stack([arm_inputs(r[3]) for r in rows]), dtype=torch.float32)
    scores[:, 1] = 0.5 * (torch.sigmoid(z[:, 1] / 4) + torch.sigmoid(arm @ model.arm_weights))
    return decode(rows, scores.numpy(), n, hands)
