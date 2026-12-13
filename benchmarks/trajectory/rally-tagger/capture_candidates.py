"""Capture all above-threshold blobs before the official online displacement gate."""
import json
import math
from pathlib import Path
import sys

from snufspin.video import probe_video
from snufspin.wasb import run_wasb


def capture(dest, key):
    projects = Path.home() / 'Projects'
    upstream = projects / 'snufspin-tracker-benchmark/upstream'
    folder = Path('../abcd') / key
    video = folder / 'clip.mp4'
    if not video.exists():
        folder = projects / 'snufspin-rally.TWYmSZ/outputs/caltennis-pilot' / key
        video = folder / 'clean.mp4'
    old = json.loads((folder / 'track.json').read_text())
    blobs = []

    def collect(frame, candidates):
        assert frame == len(blobs)
        blobs.append([[float(x) for x in (*d['xy'], d['score'])] for d in candidates])

    print('starting', key)
    track = run_wasb(probe_video(video), upstream / 'wasb',
                     upstream / 'fpfilter/pretrained_weights/wasb_tennis_best.pth.tar',
                     'cuda', candidate_sink=collect)
    for field in ('video_sha256', 'timestamps_s'):
        if json.loads(json.dumps(track[field])) != old[field]:
            raise ValueError(f'{key}: replay mismatch in {field}')
    def measured(row):
        return {p['frame']: [p['x_px'], p['y_px']] for p in row['ball_track']
                if p['provenance'] == 'measured'}
    a, b = measured(old), measured(track)
    print(key, 'different frames', len(a.keys() ^ b.keys()),
          'max shift', max((math.dist(a[i], b[i]) for i in a.keys() & b.keys()), default=0))
    assert len(blobs) == track['frame_count']
    (dest / f'{key}.json').write_text(json.dumps(dict(video_sha256=track['video_sha256'], blobs=blobs, selected=b)))
    print('captured', key, len(blobs), sum(map(len, blobs)))


if __name__ == '__main__':
    for key in sys.argv[2:]:
        capture(Path(sys.argv[1]), key)
