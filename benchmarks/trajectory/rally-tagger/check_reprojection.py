"""Paired leave-neighbor-out diagnostic on edited shots, conditional on fixed edits."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

from reproject import fit, index, project, read_rows


def check(args):
    original = index(read_rows(args.baseline / 'shots.jsonl'))
    edited = args.output / 'changed-inputs.jsonl'
    if not edited.exists():
        return {}
    probes, targets, counts = [], {}, Counter()
    raw = {r['id']: [p['time_s'] for p in r['samples']] for r in read_rows(args.reference)}
    starts = {h['id']: (row['id'], h['time_s']) for row in read_rows(args.baseline / 'events.jsonl')
              for h in row['hits']}
    for patch in read_rows(edited):
        mode, key = patch['id'].split(':', 1)
        a, b = original[key]['input'], patch['input']
        orig, new = [{p['time_s']:p['pixel'] for p in row['detections']} for row in (a, b)]
        changes = [t for t in new if orig.get(t) != new[t]]
        clip, start = starts[key]
        for t in changes:
            if t not in orig:
                measured = any(abs(x-(start+t)) < .0001 for x in raw[clip])
                counts['tagger_omissions' if measured else 'tracker_misses'] += 1
        # One common unchanged neighbor on each side, within 100 ms.
        hold = set()
        for t in changes:
            for sign in (-1, 1):
                candidates = [x for x in orig if x not in changes and 0 < sign*(x-t) <= .1]
                if candidates:
                    hold.add(min(candidates, key=lambda x: abs(x-t)))
        for j, t in enumerate(sorted(hold)):
            ident = f"{patch['id']}:{j}"
            targets[ident] = (orig[t], a['camera'])
            for label, row in [('before', a), ('after', b)]:
                ds = [d for d in row['detections'] if d['time_s'] != t]
                probes.append(dict(id=ident+label, input=dict(row, detections=ds,
                              score_frames=[dict(frame=0, time_s=t)])))
    predictions = fit(args, 'probe', probes)
    pairs = {}
    for ident, (target, camera) in targets.items():
        errors = []
        for label in ('before', 'after'):
            samples = predictions[ident+label]['samples']
            if samples:
                xy = project(camera, samples[0]['position_m'])
                if xy is not None:
                    errors.append(math.dist(xy, target))
        if len(errors) == 2:
            pairs.setdefault(ident.split(':')[0], []).append(errors)
    report = dict(gaps=dict(counts), attempted=len(targets))
    for mode, values in pairs.items():
        report[mode] = dict(paired=len(values), better=sum(y<x for x,y in values),
                            before_px=median(x for x,y in values), after_px=median(y for x,y in values))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('binary', 'checkpoint', 'reference', 'baseline', 'output'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--gpu', type=int, default=1)
    args = parser.parse_args()
    report = check(args)
    print(args.output, report)
    (args.output/'probe.json').write_text(json.dumps(report, indent=2)+'\n')
