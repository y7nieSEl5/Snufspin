"""Offline stroke experiment on the completed December review."""
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .prepare import ROOT

SOURCE = ROOT / 'backup-20261225-085250' / 'corrected.jsonl'
OUT = ROOT / 'motion-v1'
CLASSES = dict(wing=['forehand', 'backhand'], family=['groundstroke', 'volley', 'overhead', 'serve'],
               start=[False, True])


def target(row):
    if row['status'] != 'valid' or row.get('needs_timing_review'):
        return None
    label = row['label']
    # This reviewer marked positives only. Do not apply this convention to future batches.
    return dict(wing=label['wing'], family=label['family'], start=label['start'] is True)


def features(pose, hit, inputs, gap, incoming):
    """Contact-centered keypoints, flight observations and continuous context."""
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
    context = [min(gap, 5)/5, float(incoming == 'bounced'), float(incoming == 'airborne'), 0., 0.]
    if not candidates:
        return seq, context
    _, _, _, uid, player = min(candidates)
    depth = player.get('x_m')
    if depth is not None:
        context[3:] = [np.clip((depth if sign == 1 else 23.77-depth)/12, -1, 2), 1.]
    track = tracks[uid]
    for j, offset in enumerate(np.linspace(-1.5, .5, 41)):
        dt, p = min(track, key=lambda item: abs(item[0]-offset))
        if abs(dt-offset) > .04:
            continue
        l, top, r, b = p['box_xyxy_px']
        height = max(b-top, 1)
        joints = np.array(p['keypoints'][5:13], dtype=float)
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
    return seq, context


def dataset():
    by_clip = defaultdict(list)
    with SOURCE.open() as f:
        for row in map(json.loads, f):
            y = target(row)
            if y:
                item = {k: row[k] for k in ('id', 'clip', 'split', 'blind', 'source', 'detected')}
                pred = row['prediction']
                item.update(truth=y, heuristic=dict(wing=pred['wing'], family=pred['family'],
                                                   start=pred['family'] == 'serve'))
                by_clip[row['clip']].append((item, row['incoming']))
    rows, xs, cs = [], [], []
    with gzip.open(ROOT / 'full.gz') as f:
        for q in map(json.loads, f):
            k = q['k']
            if k not in by_clip:
                continue
            base = ROOT / 'release' / k
            with (base / 'shots.jsonl').open() as stream:
                shots = {s['id']: s['input'] for s in map(json.loads, stream)}
            hits = json.loads((base / 'events.jsonl').read_text())['hits']
            events = {h['id']: (h, h['time_s']-hits[i-1]['time_s'] if i else 5.)
                      for i, h in enumerate(hits)}
            for row, arrival in by_clip.pop(k):
                hit, gap = events[row['id']]
                assert row['source'] == q['pose']['video_sha256'] and row['detected'] == hit['time_s']
                x, c = features(q['pose'], hit, shots[row['id']], gap, arrival)
                rows.append(row)
                xs.append(x)
                cs.append(c)
    assert not by_clip
    return rows, torch.tensor(np.stack(xs)).transpose(1, 2), torch.tensor(cs, dtype=torch.float32)


class Motion(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(27, 32, 5, padding=2), nn.ReLU(),
                                 nn.Conv1d(32, 32, 5, padding=2), nn.ReLU(),
                                 nn.AdaptiveAvgPool1d(6), nn.Flatten(), nn.Dropout(.25))
        self.wing = nn.Linear(192, 2)
        self.family = nn.Linear(197, 4)
        self.start = nn.Linear(197, 2)

    def forward(self, x, c):
        z = self.net(x)
        full = torch.cat((z, c), dim=1)
        return self.wing(z), self.family(full), self.start(full)


def fit(x, c, y, train, test, seed, save=False):
    torch.manual_seed(seed)
    model = Motion()
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    losses = []
    for j, classes in enumerate(CLASSES.values()):
        known = y[train, j]
        counts = torch.bincount(known[known >= 0], minlength=len(classes))
        losses.append(nn.CrossEntropyLoss(weight=counts.float().clamp_min(1).rsqrt(), ignore_index=-1))
    for _ in range(45):
        for idx in train[torch.randperm(len(train))].split(64):
            logits = model(x[idx], c[idx])
            loss = sum(fn(z, y[idx, j]) for j, (fn, z) in enumerate(zip(losses, logits))
                       if (y[idx, j] >= 0).any())
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    if save:
        torch.save(model.state_dict(), OUT / f'model-{seed}.pt')
    with torch.no_grad():
        return torch.cat([z.softmax(1) for z in model(x[test], c[test])], dim=1)


def run():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    rows, x, c = dataset()
    (OUT / 'targets.jsonl').write_text(''.join(
        json.dumps(dict(id=r['id'], split=r['split'], **r['truth'])) + '\n' for r in rows))
    y = torch.tensor([[values.index(r['truth'][k]) if r['truth'][k] is not None else -1
                       for k, values in CLASSES.items()] for r in rows])
    groups = np.array(['test' if r['split'] == 'test' else
                       ('pilot' if r['clip'] in ('mar4', 'mar9', 'oct2') else r['clip'][0]) for r in rows])
    for group in sorted(set(groups)):
        train = torch.tensor(np.flatnonzero((groups != group) & (groups != 'test')))
        test = torch.tensor(np.flatnonzero(groups == group))
        probs = torch.stack([fit(x, c, y, train, test, seed, group == 'test')
                             for seed in (11, 23, 37)]).mean(0)
        for idx, vector in zip(test.tolist(), probs):
            r = rows[idx]
            r.update(group=group, model={}, probabilities={}, pose=bool(x[idx].any()))
            for (name, values), p in zip(CLASSES.items(), vector.split([2, 4, 2])):
                r['probabilities'][name] = p.tolist()
                r['model'][name] = values[int(p.argmax())]
                if name == 'wing' and not r['pose']:
                    r['model'][name] = None
        print(group, len(test), flush=True)
    (OUT / 'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))


if __name__ == '__main__':
    run()
