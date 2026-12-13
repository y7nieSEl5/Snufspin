"""Aggregate diagnostics without observation sequences or clip predictions."""
from collections import Counter
import json
from pathlib import Path
from statistics import median

from oracle import reason
from score import index, read_rows


def counts(d, name, inputs):
    rows = index(read_rows(d/(name+'.jsonl')))
    report = {}
    for key, row in rows.items():
        arm = key.split(':')[1]
        label = reason(inputs[key],row) if row['method']=='two_arc_ode' else row['reason']
        report.setdefault(arm, Counter())[label] += 1
    for line in (d/(name+'.log')).read_text().splitlines():
        if not line.startswith('ARCS '):
            continue
        _,key,*parts = line.split()
        if rows[key]['reason'] != 'reprojection_support':
            continue
        a,b,c,e = map(int,parts)
        category = ('both' if 5*c<3*e else 'incoming') if 5*a<3*b else 'outgoing'
        report.setdefault(key.split(':')[1]+'_residual_failures',Counter())[category] += 1
    return report


def support(inputs):
    pre,post,brackets = [],[],[]
    for key,job in inputs.items():
        if not key.endswith(':hits-path-mark'):
            continue
        t=job['proposal_s']
        times=[p['time_s'] for p in job['input']['detections']]
        left=[x for x in times if x<=t]
        right=[x for x in times if x>t]
        pre.append(len(left))
        post.append(len(right))
        if left and right:
            brackets.append(right[0]-left[-1])
    return dict(median_before=median(pre),median_after=median(post),few_before=sum(n<6 for n in pre),
                few_after=sum(n<4 for n in post),none_after=post.count(0),
                bracketed=len(brackets),median_bracket_ms=round(1000*median(brackets),1),
                over_70ms=sum(t>.07 for t in brackets))


def compile_summary(d):
    inputs=index(read_rows(d/'subset.jsonl'))
    result=dict(oracle=json.loads((d/'summary.json').read_text()), support=support(inputs),
                predicted=json.loads((d/'predicted/summary.json').read_text()))
    names=[prefix+gap for prefix in ('g','lock') for gap in ('0','0.15','0.25','0.40')]
    if (d/'paint.json').exists():
        result['camera']=json.loads((d/'paint.json').read_text())
        names.extend(['paint0','paint0.25'])
    result['sensitivity']={name:counts(d,name,inputs) for name in names}
    return result


if __name__=='__main__':
    print(json.dumps({s:compile_summary(Path('../oracle')/s) for s in ('test','historical')},
                     indent=2,allow_nan=False))
