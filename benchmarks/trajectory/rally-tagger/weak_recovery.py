"""Test low heatmap peaks with the same Stage2 checkpoint and shot windows."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

from reproject import fit, index, project, queries, read_rows, score, write
from check_reprojection import check


def weak_only(weak, strong):
    # An overlapping detector window can return a weak copy of a strong peak.
    return [p for p in weak if all(math.dist(p[:2], q[:2]) >= 8 for q in strong)]


def pick(weak, xy, current, estimate):
    if not weak or xy is None or estimate is None:
        return None
    best = min(weak, key=lambda p: math.dist(xy, p[:2]) + 2*math.log(.5/p[2]))
    err = math.dist(best[:2], xy)
    if err > 8 or math.dist(best[:2], estimate) > 12:
        return None
    if current is not None and math.dist(current, xy) < err+10:
        return None
    return best[:2]


def evaluate(args):
    refs = index(read_rows(args.reference))
    shots = index(read_rows(args.baseline/'shots.jsonl'))
    original = index(read_rows(args.baseline/'physics.jsonl'))
    events = list(read_rows(args.baseline/'events.jsonl'))
    stats = Counter()
    todo, lookup = [], {}
    for row in events:
        key = row['id']
        ref = refs[key]
        cache = json.loads((args.cache/f'{key}.json').read_text())
        if cache['video_sha256'] != ref['video_sha256']:
            raise ValueError('Wrong camera clip')
        weak = [weak_only(w, s) for w, s in zip(cache['weak'], cache['blobs'], strict=True)]
        # Include the selected pixels for the shot/frame alignment check.
        candidates = [w + s if w else s for w, s in zip(weak, cache['blobs'])]
        for hit in row['hits']:
            sid = hit['id']
            if sid not in shots:
                continue
            shot = shots[sid]
            conf = {d['time_s']:p for d, p in zip(shot['input']['detections'],
                                                    original[sid]['confidence'], strict=True)}
            for query, details in queries(shot, hit['time_s'], ref['frame_times_s'],
                                          candidates, Counter()):
                _, t, current, _, motion = details
                f = query['input']['score_frames'][0]['frame']
                if not weak[f] or motion is None or conf.get(t, 0.) >= .45:
                    continue
                # Reject before fitting if no weak local maximum passes the motion gate.
                close = [p for p in weak[f] if math.dist(p[:2], motion) <= 12
                         and all(0 <= x < n for x, n in zip(p, ref['camera']['image_size_px']))]
                if not close:
                    continue
                todo.append(query)
                lookup[query['id']] = sid, t, current, motion, close, bool(cache['blobs'][f])
    args.output.mkdir()
    fits = fit(args, 'weak', todo)
    stats['queries'] = len(todo)
    edits = {}
    for ident, (sid, t, current, motion, peaks, strong) in lookup.items():
        samples = fits[ident]['samples']
        if not samples:
            continue
        stats['supported'] += 1
        xy = project(shots[sid]['input']['camera'], samples[0]['position_m'])
        new = pick(peaks, xy, current, motion)
        if new is not None:
            edits.setdefault(sid, {})[t] = new
            stats['replaced' if current else 'added'] += 1
            stats['no_strong_blob'] += int(not strong)
    changed = []
    for sid, patch in edits.items():
        data = shots[sid]['input']
        points = {p['time_s']:p['pixel'] for p in data['detections']}
        points.update(patch)
        ds = [dict(time_s=t, pixel=p) for t, p in sorted(points.items())]
        changed.append(dict(id='weak:'+sid, input=dict(data, detections=ds)))
    results = fit(args, 'changed', changed)
    report = dict(inventory=dict(stats), edited_shots=len(edits))
    # Only Stage2 bounce calls enter the paired comparison.
    write(args.output/'events.jsonl', ({k:v for k,v in r.items() if k!='bounces'} for r in events))
    write(args.output/'shots.jsonl', shots.values())
    for arm, patch in [('control', {}), ('weak', edits)]:
        rows = original.copy()
        for sid in patch:
            rows[sid] = dict(results['weak:'+sid], id=sid)
        path = args.output/f'{arm}.jsonl'
        write(path, rows.values())
        report[arm] = score(args.reference, args.output, path)['aggregate']
    if any('bounces' in e for e in events):
        report['direct_bounce'] = score(args.reference, args.baseline, None)['aggregate']['bounce']
    report['neighbors'] = check(args)
    (args.output/'metrics.json').write_text(json.dumps(report, indent=2)+'\n')
    print(args.output, stats, report['neighbors'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('binary', 'checkpoint', 'reference', 'baseline', 'cache', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--gpu', type=int, default=1)
    evaluate(parser.parse_args())
