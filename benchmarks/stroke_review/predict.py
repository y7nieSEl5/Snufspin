"""Optional wing predictions for a replay folder and matching player tracks."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .motion import CLASSES, OUT, Motion, features


def predict(events, shots, pose, checkpoint=OUT):
    if not events.get('video_sha256') or events['video_sha256'] != pose['video_sha256']:
        raise ValueError('Player tracks and events must identify the same video')
    items = []
    for h in events['hits']:
        if h.get('direction') not in ('incoming_to_far', 'incoming_to_near'):
            continue
        # The wing head consumes only the sequence. Context is ignored here.
        x, _ = features(pose, h, shots[h['id']], 0., 'unknown')
        if x.any():
            items.append((h['id'], x))
    if not items:
        return {}
    batch = torch.tensor(np.stack([x for _, x in items])).transpose(1, 2)
    model = Motion().eval()
    scores = []
    with torch.no_grad():
        for seed in (11, 23, 37):
            model.load_state_dict(torch.load(checkpoint / f'model-{seed}.pt', weights_only=True))
            scores.append(model.wing(model.net(batch)).softmax(1))
    return {uid: dict(wing=CLASSES['wing'][int(p.argmax())], forehand_score=float(p[0]))
            for (uid, _), p in zip(items, torch.stack(scores).mean(0))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('players', type=Path)
    args = parser.parse_args()
    events = json.loads((args.run / 'events.jsonl').read_text())
    with (args.run / 'shots.jsonl').open() as stream:
        shots = {r['id']: r['input'] for r in map(json.loads, stream)}
    print(json.dumps(predict(events, shots, json.loads(args.players.read_text())), indent=2))
