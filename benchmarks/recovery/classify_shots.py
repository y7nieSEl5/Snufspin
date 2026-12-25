"""Replay classification on one saved selector run without rerunning inference."""
import argparse
from collections import Counter
import json
from pathlib import Path

from snufspin.flight_evidence import player_window
from snufspin.select_shots import write_rows
from snufspin.players import with_continuity
from snufspin.stroke_pose import add_hand_arguments
from snufspin.shot_classification import annotate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('players', type=Path)
    parser.add_argument('output', type=Path)
    add_hand_arguments(parser)
    args = parser.parse_args()

    def read(name):
        with (args.run / name).open() as stream:
            return {row['id']: row for row in map(json.loads, stream)}

    events = json.loads((args.run / 'events.jsonl').read_text())
    shots, physics = read('shots.jsonl'), read('physics.jsonl')
    players = json.loads(args.players.read_text())
    if events.get('video_sha256', players['video_sha256']) != players['video_sha256']:
        parser.error('events and players refer to different videos')
    hits = events['hits']
    times = players['timestamps_s']
    frames = with_continuity(times, players['frames'])
    windows = {}
    for h in hits:
        size = shots[h['id']]['input']['camera']['image_size_px']
        if size != [players['width'], players['height']] or not 0 <= h['time_s'] <= times[-1]:
            parser.error('camera dimensions or hit times do not match player data')
        windows[h['id']] = player_window(times, frames, h['time_s'], 0)
    annotate(hits, shots, physics, windows, dict(near=args.near_hand, far=args.far_hand))
    args.output.mkdir(parents=True)
    write_rows(args.output / 'events.jsonl', [events])
    write_rows(args.output / 'shots.jsonl', shots.values())
    write_rows(args.output / 'physics.jsonl', physics.values())
    for field in ('family', 'wing', 'style', 'incoming'):
        print(field, Counter(physics[h['id']].get('classification', {}).get(field) for h in hits))


if __name__ == '__main__':
    main()
