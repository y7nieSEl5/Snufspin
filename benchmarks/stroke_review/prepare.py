"""Replay the classifier on cached selector outputs and pair with reviewed hit times."""
import gzip
import hashlib
import json
import random
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from snufspin.flight_evidence import player_window
from snufspin.shot_classification import annotate

ROOT = Path('outputs/stroke-review')


def video(key, digest):
    for path in [Path(f'outputs/caltennis-pilot/{key}/clean.mp4'),
                 *Path('outputs').glob(f'rally-*/raw/{key}/clip.mp4'),
                 Path(f'outputs/rally-independent-02/review/raw/{key}/clip.mp4'),
                 *Path('outputs').glob(f'rally-*/*/{key}.mp4')]:
        if not path.exists():
            continue
        with path.open('rb') as f:
            sha = hashlib.file_digest(f, 'sha256').hexdigest()
        if sha == digest:
            return path
        if path.with_suffix('.json').exists():
            meta = json.loads(path.with_suffix('.json').read_text())
            if meta.get('video_sha256') == digest and meta.get('proxy_sha256') == sha:
                return path
    raise ValueError(f'No verified video for {key}')


def pairs(hits, truth):
    # Keep only isolated matches. Never use a timing mark as a stroke label.
    edges = [(i, j) for i, h in enumerate(hits) for j, t in enumerate(truth)
             if abs(h['time_s'] - t) <= .100]
    left = Counter(i for i, j in edges)
    right = Counter(j for i, j in edges)
    return {i: truth[j] for i, j in edges if left[i] == right[j] == 1}


def prelabel(c):
    family = c.get('family')
    return dict(family=family, wing=None if family == 'serve' else c.get('wing'),
                style=c.get('style'), start=True if family == 'serve' else None)


def prepare(q, truth):
    key, pose = q['k'], q['pose']
    sha = pose['video_sha256']
    path = video(key, sha)
    base = ROOT / 'release' / key

    def read(name):
        with (base / (name + '.jsonl')).open() as f:
            return {r['id']: r for r in map(json.loads, f)}

    hits = json.loads((base / 'events.jsonl').read_text())['hits']
    shots, fits = read('shots'), read('physics')
    for fit in fits.values():
        fit.pop('classification', None)
    ts, frames = pose['timestamps_s'], pose['frames']
    windows = {h['id']: player_window(ts, frames, h['time_s'],
                                      shots[h['id']]['input']['duration_s']) for h in hits}
    annotate(hits, shots, fits, windows)
    matched = pairs(hits, truth)
    rows = []
    w, h = next(iter(shots.values()))['input']['camera']['image_size_px']
    for i, t in matched.items():
        hit = hits[i]
        uid = hit['id']
        c = fits[uid].get('classification') or {}
        side = {'incoming_to_far': 'near', 'incoming_to_near': 'far'}.get(hit.get('direction'))
        track = (c.get('pose') or {}).get('track_id')
        boxes = [(abs(dt), p['box_xyxy_px']) for dt, frame in windows[uid] if abs(dt) < .16
                 for p in frame.get(side, []) if p.get('visible') and p['track_id'] == track]
        center = None
        if boxes:
            x, y, r, b = min(boxes)[1]
            center = [(x+r)/(2*w), (y+b)/(2*h)]
        rows.append(dict(id=uid, clip=key, source=sha, time=t, detected=hit['time_s'],
                         split='test' if key in ('p2', 'p3') else 'train',
                         prediction=prelabel(c), side=side, center=center,
                         incoming=c.get('incoming'), flag=c.get('review_only')))
    pts = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'packet=pts_time', '-of', 'csv=p=0', path], text=True)
    times = sorted(float(line.split(',')[0]) for line in pts.splitlines() if line.strip())
    assert abs(times[-1] - q['ts'][-1]) < .12, key
    overlay = []
    for t, frame in zip(ts, frames):
        people = [p['keypoints'] for s in ('near', 'far') for p in frame[s]
                  if p['visible'] and p.get('keypoints')]
        overlay.append([t, people])
    (ROOT / f'{key}.json').write_text(json.dumps(dict(times=times, pose=overlay, size=[w, h])))
    return str(path), rows, len(hits)


def main():
    refs = json.loads((ROOT / 'refs.json').read_text())
    videos, groups = {}, defaultdict(list)
    total = 0
    with gzip.open(ROOT / 'full.gz') as f:
        for q in map(json.loads, f):
            k = q['k']
            path, rows, n = prepare(q, refs[k]['truth'])
            total += n
            videos[k] = path
            groups[k if k in ('mar4', 'mar9', 'oct2') else k[0]].extend(rows)
    rng = random.Random(425)
    first, rest = [], []
    for group in groups.values():
        rng.shuffle(group)
        first.extend(group[:24])
        rest.extend(group[24:])
    for batch in (first, rest):
        batch.sort(key=lambda x: (x['prediction']['family'] is None, x['clip'], x['time']))
    rows = first + rest
    for row in rows:
        row['blind'] = rng.random() < .05
    print(total, len(rows), len(first), Counter(r['split'] for r in rows),
          Counter(r['prediction']['family'] for r in rows))
    assert len({r['id'] for r in rows}) == len(rows)
    (ROOT / 'queue.json').write_text(json.dumps(dict(videos=videos, rows=rows, pilot=len(first))))


if __name__ == '__main__':
    main()
