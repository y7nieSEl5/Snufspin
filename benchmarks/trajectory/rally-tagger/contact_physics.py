"""Compare a continuous frozen fit to two independent fits around a proposed hit."""
from pathlib import Path
import sys
import json
import numpy as np

from feedback import physics
from frame_score import peaks
from reproject import index, read_rows, write, project


def proposals(folder):
    v3 = index(read_rows(folder/'ball/B/events.jsonl'))
    v5 = index(read_rows(folder/'v5b-real/B/frames.jsonl'))
    for row in read_rows(folder/'B.jsonl'):
        k = row['id']
        old = [h['time_s'] for h in v3[k]['hits']]
        direct = peaks(v5[k],0,.10)
        # Keep one proposal per peak. Include observation-only candidates.
        candidates = []
        for t,p in direct:
            near = min(old,key=lambda x:abs(x-t),default=None)
            if near is not None and abs(near-t)>.14:
                near = None
            candidates.append((t,p,near))
        for t in old:
            if not any(n==t for _,_,n in candidates):
                candidates.append((t,0.,t))
        yield row,sorted(candidates),v5[k]


def windows(row,t):
    ds = [d for d in row['samples'] if .015<abs(d['time_s']-t)<=.5]
    groups = [[d for d in ds if d['time_s']<t],[d for d in ds if d['time_s']>t]]
    if any(len(g)<6 or g[-1]['time_s']-g[0]['time_s']<.12 or
           min(abs(d['time_s']-t) for d in g)>.15 for g in groups):
        return []
    result = []
    for part in [ds,*groups]:
        start = part[0]['time_s']
        result.append(dict(camera=row['camera'],duration_s=part[-1]['time_s']-start+.0001,
                           detections=[dict(d,time_s=d['time_s']-start) for d in part],
                           score_frames=[],pre_contact=None))
    return result


def compare(fits,inputs):
    # Index residuals by original observation, never compare different supports.
    errors = []
    for fit,data in zip(fits,inputs,strict=True):
        samples = {round(d['time_s'],4):d['position_m'] for d in fit['samples']}
        residuals = []
        for d in data['detections']:
            pos = samples.get(round(d['time_s'],4))
            pred = project(data['camera'],pos) if pos else None
            residuals.append(np.linalg.norm(np.subtract(pred,d['pixel'])) if pred else np.nan)
        errors.append(np.array(residuals))
    both = errors[0]
    split = np.concatenate(errors[1:])
    valid = np.isfinite(both)&np.isfinite(split)
    cut = len(errors[1])
    if min(valid[:cut].sum(),valid[cut:].sum())<4 or valid.mean()<.6:
        return {}
    a,b = [float(np.minimum(x[valid],30).mean()) for x in [both,split]]
    return dict(continuous=a,split=b,improvement=a-b,coverage=float(valid.mean()))


def run(folder,out,gpu,fit=physics):
    out.mkdir()
    queries = []
    lookup = {}
    for row,candidates,_ in proposals(folder):
        for t,p,near in candidates:
            inputs = windows(row,t)
            if inputs:
                ids = []
                for data in inputs:
                    ids.append(str(len(queries)))
                    queries.append(dict(id=ids[-1],input=data))
                lookup[row['id'],t] = ids,inputs
    write(out/'windows.jsonl',queries)
    if queries:
        fit(gpu,out/'windows.jsonl',out/'fits.jsonl')
        fits = index(read_rows(out/'fits.jsonl'))
    report = [dict(id=k,time_s=t,**compare([fits[i] for i in ids],data))
              for (k,t),(ids,data) in lookup.items()]
    write(out/'evidence.jsonl',report)
    print(len(report),sum('improvement' in r for r in report),'supported')


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
