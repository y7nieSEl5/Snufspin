"""Build selector contact inputs with the live-play benchmark on PYTHONPATH."""
import argparse
import json
from pathlib import Path


def record(path, clip):
    with path.open() as stream:
        rows = [row for row in map(json.loads, stream) if row['id'] == clip]
    if len(rows) != 1:
        raise ValueError(f'expected one record for {clip} in {path}')
    return rows[0]


def swing_scores(track, pose, model):
    """Scan each distant player independently, hiding the ball before feature extraction."""
    import numpy as np
    import torch
    from phase_model import grid
    from stroke_net import WIDTH, sequences

    times = grid(track)
    scores = {}
    for start in range(0, len(times), 900):
        count = min(900, len(times) - start)
        center = times[start] + (count // 2) / 30
        for _, pid, side, arr in sequences(dict(track, samples=[]), pose, [center], count // 2):
            if side != 'far':
                continue
            with torch.inference_mode():
                prob = model(torch.from_numpy(arr)[None])[0, :count].sigmoid().numpy()
            # Match the timing model's minimum wrist visibility requirement.
            visible = (arr[:, [14, 17]] > 0).any(1)
            valid = np.convolve(visible, np.ones(WIDTH), mode='valid')[:count] >= 4
            scores.setdefault(pid, np.zeros(len(times)))[start:start+count] = prob * valid
    return {pid: values.tolist() for pid, values in scores.items()}


def main():
    from contact_timing import load_timing
    from phase_model import continuous, grid

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--swings', action='store_true', help='include per-player ball-free swing scores')
    parser.add_argument('clip')
    for name in ('inputs', 'frames', 'players', 'weights', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    track = record(args.inputs, args.clip)
    frames = record(args.frames, args.clip)
    pose = json.loads(args.players.read_text())
    pose.setdefault('id', args.clip)
    track.setdefault('video_sha256', pose['video_sha256'])
    track.setdefault('frame_times_s', frames['frame_times_s'])
    if frames.get('video_sha256', track['video_sha256']) != track['video_sha256']:
        raise ValueError('frame score video mismatch')
    model = load_timing(args.weights)
    motion = continuous(track, pose, model)
    result = dict(id=args.clip, video_sha256=track['video_sha256'], frames=frames,
                  times_s=grid(track).tolist(), motion=motion[:, :, :2].tolist())
    if args.swings:
        result['swings'] = swing_scores(track, pose, model)
    with args.output.open('x') as stream:
        json.dump(result, stream, allow_nan=False)


if __name__ == '__main__':
    main()
