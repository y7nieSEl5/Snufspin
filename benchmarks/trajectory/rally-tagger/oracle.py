"""Counterfactual Stage2 diagnostics. Annotated event times are for evaluation only."""
import argparse
from collections import Counter
import json
from pathlib import Path

from frame_score import reference, reviewed, reviewed_interval
from reproject import fit, index, read_rows
from score import match_pairs


def eligible(row):
    hits = reference(row, 'hit')
    bounces = reference(row, 'bounce')
    for i, (a, b) in enumerate(zip(hits, hits[1:])):
        marks = [t for t in bounces if a < t < b]
        if len(marks) == 1 and reviewed_interval(row, a, b):
            yield i, a, b, marks[0]


def cut(track, a, b):
    ds = [dict(time_s=p['time_s']-a, pixel=p['pixel']) for p in track['samples']
          if a <= p['time_s'] < b]
    return dict(camera=track['camera'], duration_s=b-a, detections=ds,
                pre_contact=None, score_frames=[])


def prepare(root, split):
    refs = index(read_rows(root/('abcd/labeled/test.jsonl' if split=='test' else 'candidates/historical.jsonl')))
    tracks = index(read_rows(root/f'weak/{split}.jsonl'))
    models = {}
    for model in ('ball', 'v5b-real'):
        base = root/f'weak/eval-path-{model}-{split}'
        shots = index(read_rows(base/'shots.jsonl'))
        for patch in read_rows(base/'changed-inputs.jsonl'):
            shots[patch['id'].split(':')[1]] = patch
        models[model] = index(read_rows(base/'events.jsonl')), shots
    jobs, truth = [], {}
    for key, ref in refs.items():
        track = tracks[key]
        assert ref['frame_times_s'] == track['frame_times_s']
        for i, a, b, t in eligible(ref):
            name = f'{key}-{i}'
            truth[name] = dict(clip=key, start=a, end=b, bounce=t)
            def add(arm, data, start, marked):
                if len(data['detections']) < 2:
                    return
                row = dict(id=f'{name}:{arm}', input=data, target_s=t-start)
                if marked:
                    if not 0 < t-start < data['duration_s']:
                        return
                    row['proposal_s'] = t-start
                jobs.append(row)
            for model, (events, shots) in models.items():
                hits = sorted((h for h in events[key]['hits'] if reviewed(ref,'hit',h['time_s'])),
                              key=lambda h:h['time_s'])
                pairs = dict(match_pairs(reference(ref,'hit'),[h['time_s'] for h in hits],.1))
                if i not in pairs or pairs.get(i+1) != pairs[i]+1:
                    continue
                h = hits[pairs[i]]
                if h['id'] not in shots:
                    continue
                start = h['time_s']
                windows = {'deployed': shots[h['id']]['input'],
                           'path': cut(track, start, hits[pairs[i]+1]['time_s'])}
                for source, data in windows.items():
                    for marked in (False, True):
                        add(f'{model}-{source}-{"mark" if marked else "auto"}', data, start, marked)
            for source, data in [('path', cut(track,a,b)), ('online', cut(ref,a,b))]:
                for marked in (False, True):
                    add(f'hits-{source}-{"mark" if marked else "auto"}', data, a, marked)
            for width in (.25, .40, .60):
                start = max(a,t-width)
                add(f'local-{width}', cut(track,start,min(b,t+width)), start, True)
    return truth, jobs


def reason(job, result):
    if result['method']=='two_arc_ode':
        return 'timed' if abs(job['target_s']-result['refined_bounce_s']) <= .1 else 'mistimed'
    if 'proposal_s' not in job or result['detected_bounce'] is not None:
        return result['reason']
    ds = job['input']['detections']
    t = job['proposal_s']
    for suffix, times in [('raw',[d['time_s'] for d in ds]),
                          ('trusted',[d['time_s'] for d,p in zip(ds,result['confidence'],strict=True) if p>=.45])]:
        if sum(x<=t for x in times)<6 or sum(x>t for x in times)<4:
            return suffix+'_count'
        gaps = sorted(b['time_s']-a['time_s'] for a,b in zip(ds,ds[1:]))
        limit = min(.15,max(.07,3.5*gaps[len(gaps)//2]))
        if min(x for x in times if x>t)-max(x for x in times if x<=t)>limit:
            return suffix+'_gap'
    return 'other_rejected_proposal'


def summarize(truth, jobs, results):
    arms = {}
    for job in jobs:
        key, arm = job['id'].split(':')
        arms.setdefault(arm,{})[key] = reason(job,results[job['id']])
    report = {}
    for arm, outcomes in sorted(arms.items()):
        counts = Counter(outcomes.values())
        counts['absent'] = len(truth)-len(outcomes)
        same = arms['hits-path-mark']
        report[arm] = dict(counts=counts, gained_with_full_oracle=sum(
            v=='timed' and outcomes.get(k)!='timed' for k,v in same.items()),
            lost_with_full_oracle=sum(v=='timed' and same.get(k)!='timed' for k,v in outcomes.items()))
    return report


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('binary','checkpoint','root','output'):
        p.add_argument(arg,type=Path)
    p.add_argument('split',choices=('test','historical'))
    p.add_argument('--gpu',type=int,default=1)
    args=p.parse_args()
    truth,jobs=prepare(args.root,args.split)
    args.output.mkdir()
    (args.output/'truth.json').write_text(json.dumps(truth))
    print(len(truth),len(jobs),flush=True)
    results=fit(args,'oracle',jobs)
    report=summarize(truth,jobs,results)
    (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    for name, item in report.items():
        print(name,dict(item['counts']))
