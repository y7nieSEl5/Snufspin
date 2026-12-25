"""Optional wing predictions for a replay folder and matching player tracks."""
import argparse
import json
from pathlib import Path

from snufspin.wing import Wing, predict_wings


def export(checkpoint, output):
    """Package only the shared encoder and wing parameters."""
    import torch

    keys = Wing().state_dict().keys()
    states = []
    for seed in (11, 23, 37):
        state = torch.load(checkpoint / f'model-{seed}.pt', map_location='cpu', weights_only=True)
        states.append({k: state[k] for k in keys})
    torch.save(states, output)


def predict(events, shots, pose):
    if not events.get('video_sha256') or events['video_sha256'] != pose['video_sha256']:
        raise ValueError('Player tracks and events must identify the same video')
    return predict_wings(events['hits'], shots, pose)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('players', type=Path)
    args = parser.parse_args()
    events = json.loads((args.run / 'events.jsonl').read_text())
    with (args.run / 'shots.jsonl').open() as stream:
        shots = {r['id']: r['input'] for r in map(json.loads, stream)}
    print(json.dumps(predict(events, shots, json.loads(args.players.read_text())), indent=2))
