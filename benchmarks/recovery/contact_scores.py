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


def main():
    from contact_timing import load_timing
    from phase_model import continuous, grid

    parser = argparse.ArgumentParser(description=__doc__)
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
    motion = continuous(track, pose, load_timing(args.weights))
    with args.output.open('x') as stream:
        json.dump(dict(id=args.clip, video_sha256=track['video_sha256'], frames=frames,
                       times_s=grid(track).tolist(), motion=motion[:, :, :2].tolist()),
                  stream, allow_nan=False)


if __name__ == '__main__':
    main()
