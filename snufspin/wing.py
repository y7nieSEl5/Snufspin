"""Contact-centered FH/BH inference shared with the offline trainer."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

WEIGHTS = Path(__file__).with_name('wing-v1.pt')
WINGS = ['forehand', 'backhand']


def sequence(pose, hit, inputs, hands=None):
    """Contact-centered keypoints, flight observations and player depth."""
    side = 'near' if hit['direction'] == 'incoming_to_far' else 'far'
    sign = 1 if side == 'near' else -1
    axis = inputs['camera']['world_to_camera'][0][1]
    flip = -sign if axis > 0 else sign
    t = hit['time_s']
    times = np.asarray(pose['timestamps_s'])
    tracks = defaultdict(list)
    for i in range(*np.searchsorted(times, [t-1.55, t+.56])):
        for p in pose['frames'][i][side]:
            if p['visible'] and p.get('keypoints'):
                tracks[p['track_id']].append((times[i]-t, p))
    ball = [(p['time_s'], p['pixel']) for p in inputs['detections'] if p['time_s'] <= .55]
    candidates = []
    for uid, track in tracks.items():
        dt, p = min(track, key=lambda item: abs(item[0]))
        if abs(dt) > .15:
            continue
        l, top, r, b = p['box_xyxy_px']
        distance = 0
        if ball and ball[0][0] < .12:
            x, y = ball[0][1]
            distance = np.hypot(x-(l+r)/2, y-(top+b)/2)/max(1, b-top)
        candidates.append((uid != inputs.get('contact_track_id'), distance, abs(dt), uid, p))
    seq = np.zeros((41, 27), np.float32)
    if not candidates:
        return seq, None
    _, _, _, uid, player = min(candidates)
    if inputs.get('contact_track_id') not in (None, uid):
        return seq, None
    hands = hands or {}
    hand = hands.get((side, uid), hands.get(side, 'right'))
    if hand not in ('left', 'right'):
        raise ValueError('racket hand must be left or right')
    if hand == 'left':
        flip *= -1
    depth = player.get('x_m')
    track = tracks[uid]
    for j, offset in enumerate(np.linspace(-1.5, .5, 41)):
        dt, p = min(track, key=lambda item: abs(item[0]-offset))
        if abs(dt-offset) > .04:
            continue
        l, top, r, b = p['box_xyxy_px']
        height = max(b-top, 1)
        joints = np.array(p['keypoints'][5:13], dtype=float)
        if hand == 'left':
            # Reflect the anatomy as well as the lateral joint and ball positions.
            joints = joints[[1, 0, 3, 2, 5, 4, 7, 6]]
        torso = joints[[0, 1, 6, 7]]
        torso = torso[torso[:, 2] >= .35]
        if len(torso) < 2:
            continue
        center = torso[:, :2].mean(0)
        joints[:, :2] = np.clip((joints[:, :2]-center)*[flip, 1]/height, -1.5, 1.5)
        joints[:, :2] *= joints[:, 2:]
        seq[j, :24] = joints.flatten()
        if ball:
            when, xy = min(ball, key=lambda item: abs(item[0]-offset))
            if abs(when-offset) <= .04:
                seq[j, 24:26] = np.clip((xy-center)*[flip, 1]/height, -2, 2)
                seq[j, 26] = 1
    return seq, depth


class Wing(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(27, 32, 5, padding=2), nn.ReLU(),
                                 nn.Conv1d(32, 32, 5, padding=2), nn.ReLU(),
                                 nn.AdaptiveAvgPool1d(6), nn.Flatten(), nn.Dropout(.25))
        self.wing = nn.Linear(192, 2)

    def forward(self, x):
        return self.wing(self.net(x))


@lru_cache(maxsize=1)
def ensemble():
    models = []
    for state in torch.load(WEIGHTS, map_location='cpu', weights_only=True):
        model = Wing()
        model.load_state_dict(state)
        models.append(model.eval())
    return models


@torch.inference_mode()
def predict_wings(hits, inputs, pose, hands=None):
    items = []
    for hit in hits:
        if hit.get('direction') not in ('incoming_to_far', 'incoming_to_near'):
            continue
        uid = hit['id']
        # Reviewed cameras span |axis| = 0.807 to 1. Avoid extrapolating to sidelines.
        if abs(inputs[uid]['camera']['world_to_camera'][0][1]) < .80:
            continue
        x, _ = sequence(pose, hit, inputs[uid], hands)
        if x.any():
            items.append((uid, x))
    if not items:
        return {}
    batch = torch.tensor(np.stack([x for _, x in items])).transpose(1, 2)
    scores = torch.stack([model(batch).softmax(1) for model in ensemble()]).mean(0)
    return {uid: dict(wing=WINGS[int(p.argmax())], forehand_score=float(p[0]))
            for (uid, _), p in zip(items, scores)}
