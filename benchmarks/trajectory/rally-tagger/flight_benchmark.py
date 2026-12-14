"""Replay Combined with only the frame tagger swapped. All inference uses the original binary."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from feedback import sources
from frame_data import sha256
from frame_score import score
from retention import complement, evaluate, plan
from reproject import index, read_rows, write


def prepare(run, validation, old_tracks):
    run.mkdir()
    reference = validation/'reference'
    for file, digest in json.loads((reference/'hashes.json').read_text()).items():
        if sha256(Path(file)) != digest:
            raise ValueError(f'Frozen asset changed: {file}')
    fresh = index(read_rows(reference/'tracks.jsonl'))
    masks = index(read_rows(validation/'audit-final/masks.jsonl'))
    if masks.keys()!=fresh.keys():
        raise ValueError('Incomplete review')
    historical = index(read_rows(old_tracks))
    old = index(r for path in sources.values() for r in read_rows(path))
    if old.keys()!=historical.keys() or old.keys() & fresh.keys():
        raise ValueError('Unexpected clip IDs')
    for k,row in historical.items():
        if row['frame_times_s']!=old[k]['frame_times_s']:
            raise ValueError('Historical clock mismatch')
        row['video_sha256'] = old[k]['video_sha256']
    for k,r in masks.items():
        if r['video_sha256']!=fresh[k]['video_sha256']:
            raise ValueError('Validation source changed')
        known = [[a,math.nextafter(b,-math.inf)] for a,b in complement(r['unknown_s'],r['interval_s'][1])]
        events = [dict(e,uncertain_s=.1) if e['uncertain'] else e for e in r['events']]
        fresh[k] = dict(fresh[k],events=events,downtime_s=r['downtime_s'],
                        coverage_s={name:known for name in ('hit','bounce','net')})
    write(run/'validation.jsonl',fresh.values())
    write(run/'historical.jsonl',(dict(old[k],samples=row['samples'],camera=row['camera'])
                                  for k,row in historical.items()))
    # Separate labels from inputs. All models see only the precomputed ball path and camera.
    write(run/'inputs.jsonl',({f:r[f] for f in ('id','camera','frame_times_s','samples','video_sha256')}
                              for r in [*fresh.values(),*historical.values()]))


def run_arm(args):
    root = args.run
    dest = root/args.name
    inputs = root/'inputs.jsonl'
    binary = args.binary
    flags = [binary,'--gpu',args.gpu]
    subprocess.run([sys.executable,Path(__file__).with_name('detect_contacts.py'), inputs,dest,
                    '--binary',binary,'--gpu',args.gpu,'--v3',args.v3,'--v5',args.v5],check=True)
    detected = dest/'detected'
    stage = detected/'stage.jsonl'
    subprocess.run([*flags,'infer-real-physics',args.stage,detected/'shots.jsonl',stage,
                    '--adaptive-bounce-gaps'],check=True)
    report = {}
    for split in ['validation','historical']:
        truth = root/f'{split}.jsonl'
        keys = index(read_rows(truth)).keys()
        sub = dest/split
        sub.mkdir()
        for src in [detected,dest/'v5b-real/B']:
            out = sub/src.name
            out.mkdir()
            calls = [r for r in read_rows(src/'events.jsonl') if r['id'] in keys]
            write(out/'events.jsonl',calls)
            ids = {h['id'] for row in calls for h in row['hits']}
            for file in ['shots.jsonl','stage.jsonl'] if src==detected else ['shots.jsonl']:
                write(out/file,(r for r in read_rows(src/file) if r['id'] in ids))
            scores = score(truth,out,out/'stage.jsonl' if src==detected else None)
            (out/'scores.json').write_text(json.dumps(scores,indent=2))
            suffix = '' if src==detected else '_frame'
            report[split+suffix] = scores['aggregate']
    labels = index(read_rows(args.validation/'audit-final/masks.jsonl'))
    calls = index(read_rows(detected/'events.jsonl'))
    props = index(read_rows(detected/'proposals.jsonl'))
    paths = index(read_rows(inputs))
    pred = {k:plan(paths[k],calls[k]['hits'],props[k]['proposals']) for k in labels}
    if args.name=='current':
        original = index(read_rows(args.validation/'reference/proposed.jsonl'))
        if original!=pred:
            raise ValueError('Frozen detector did not replay exactly')
    retention = evaluate(pred,labels)
    if retention['total']['matched_100']!=report['validation']['hit']['100ms']['matched']:
        raise ValueError('Scorer disagreement')
    report['retention'] = retention['total']
    report['active_dead_removed'] = retention['active_clips']['dead_removed']
    meta = json.loads((args.v5/'tagger.json').read_text())
    weights = args.v5/(f"weights-{meta['epoch']:03}.bpk" if meta.get('versioned_weights') else 'weights.bpk')
    report['sha256'] = {name:sha256(path) for name,path in dict(
        binary=binary,stage=args.stage/'weights.bpk',v3=args.v3/'weights.bpk',
        event=weights,inputs=inputs).items()}
    (dest/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    for split in ('validation','historical'):
        print(split,report[split]['hit']['100ms'],report[split]['shot_intervals'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('name')
    parser.add_argument('--validation',type=Path,default=Path('../validation'))
    parser.add_argument('--historical',type=Path,default=Path('../feedback/B.jsonl'))
    parser.add_argument('--gpu',default='1')
    for key in ['binary','stage','v3','v5']:
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    if args.name=='current':
        prepare(args.run,args.validation,args.historical)
    run_arm(args)
