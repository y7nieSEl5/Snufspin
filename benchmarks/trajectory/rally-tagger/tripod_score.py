"""Verify pre-review predictions and require all three independent reviews before scoring."""
import argparse
import json
from pathlib import Path

from annotate import blind_batch
from frame_data import sha256
from review_audit import compare, labels_for
from retention import evaluate, index, read_rows


def score(root, session):
    for line in Path(__file__).with_name('tripod.sha256').read_text().splitlines():
        expected, file = line.split()
        if sha256(root/file) != expected:
            raise ValueError(f'Frozen result changed for {file}')
    clips,_ = blind_batch(root/'tripod')
    tracks = index(read_rows(root/'reference/tracks.jsonl'))
    for key,clip in clips.items():
        row = tracks[key]
        if clip['times'] != row['frame_times_s'] or row['video_sha256'] != clip['video_sha256']:
            raise ValueError(f'Source or timestamps changed for {key}')
    labels = labels_for(clips,session,dict(revision=session['revision'],initial={},exclude_frames={}))
    return dict(revision=session['revision'],events=compare(labels,root/'reference/combined'),
                guarded=evaluate(index(read_rows(root/'guarded.jsonl')),labels),
                quiet=evaluate(index(read_rows(root/'quiet.jsonl')),labels))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('session',type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.root,json.loads(args.session.read_text())),indent=2,allow_nan=False))
