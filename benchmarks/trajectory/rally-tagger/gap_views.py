"""Check temporal alignment using camera rays alone before comparing reprojections."""
import json
from pathlib import Path
import numpy as np


def rays(row):
    cam = row['camera']
    samples = row['samples']
    t = np.array([s['time_s'] for s in samples])
    xy = np.array([s['pixel'] for s in samples])
    uv = (xy-cam['principal_px'])/cam['focal_px']
    directions = np.column_stack((uv,np.ones(len(t)))) @ cam['world_to_camera']
    return t, directions/np.linalg.norm(directions,axis=1)[:,None], np.array(cam['position_m'])


def nearest(times, target):
    i = np.clip(np.searchsorted(times,target),1,len(times)-1)
    return i-(target-times[i-1] < times[i]-target).astype(int)


def align(a,b):
    ta,u,c = rays(a)
    tb,v,d = rays(b)
    def scores(dt):
        j = nearest(tb,ta+dt)
        dot = (u*v[j]).sum(1)
        x = u@(d-c)
        y = v[j]@(d-c)
        along = (x-dot*y)/np.maximum(1-dot**2,1e-10)
        other = dot*along-y
        p = c+u*along[:,None]
        q = d+v[j]*other[:,None]
        error = np.linalg.norm(p-q,axis=1)
        valid = ((abs(ta+dt-tb[j])<.010) & (along>0) & (other>0) &
                 (p[:,2]>0) & (p[:,2]<5) & (abs(p[:,0]-11.885)<17) & (abs(p[:,1]-5.5)<8))
        weight = valid*np.exp(-.5*(error/.06)**2)
        return [weight[ta<37.5].sum(),weight[ta>=37.5].sum()]
    grid = np.arange(-480,481)/60
    values = np.array([scores(t) for t in grid])
    offsets=grid[values.argmax(axis=0)]
    return offsets,values,grid


def residual(fit, start, other, offset):
    # Compare with the opposite view's independently selected image positions.
    # Restrict to the half not used to estimate the lag, and interpolate only short gaps.
    from reproject import project
    pix = other['samples']
    times = np.array([p['time_s'] for p in pix])
    errors = []
    for sample in fit['samples']:
        t = start + sample['time_s'] + offset
        if min(t,t-offset) < 37.5:
            continue
        j = np.searchsorted(times,t)
        if j == 0 or j == len(times) or times[j]-times[j-1] > .051:
            continue
        point = project(other['camera'],sample['position_m'])
        if point is None or any(x<0 or x>=n for x,n in zip(point,other['camera']['image_size_px'])):
            continue
        w = (t-times[j-1])/(times[j]-times[j-1])
        measured = (1-w)*np.array(pix[j-1]['pixel'])+w*np.array(pix[j]['pixel'])
        errors.append(float(np.linalg.norm(measured-point)))
    return errors


def diagnostics(root):
    from score import index, read_rows
    from statistics import median
    rows = index(read_rows(root/'ref.jsonl'))
    partners = {}
    report = {'sync':{}}
    for a,b in [('view10','view11'),('view12','view13'),('view65','view66')]:
        offsets, values, grid = align(rows[a],rows[b])
        ratio=values.max(axis=0)/np.maximum(np.median(values,axis=0),1)
        usable = bool(abs(offsets[0]-offsets[1])<=.034 and min(ratio)>3)
        report['sync'][a] = dict(other=b, offsets_s=offsets.tolist(), peak_ratios=ratio.tolist(),
                                  usable=usable)
        if usable:
            partners[a] = b, offsets[0]
            partners[b] = a, -offsets[0]
    for model in ('ball','v5b-real'):
        folder=root/model
        events=list(read_rows(folder/'events.jsonl'))
        strict=index(read_rows(folder/'strict.jsonl'))
        report[model]={}
        for arm in ('strict','adaptive','global'):
            fits=index(read_rows(folder/f'{arm}.jsonl'))
            groups={'all':[], 'additional':[]}
            for row in events:
                if row['id'] not in partners:
                    continue
                b, offset=partners[row['id']]
                for hit in row['hits']:
                    key=hit['id']
                    if key not in fits or fits[key]['method']!='two_arc_ode':
                        continue
                    errors=residual(fits[key],hit['time_s'],rows[b],offset)
                    if len(errors)>=6:
                        groups['all'].append(median(errors))
                        if strict[key]['method']!='two_arc_ode':
                            groups['additional'].append(median(errors))
            report[model][arm]={k:dict(shots=len(v),median_px=median(v) if v else None,
                    within_20px=sum(e<=20 for e in v)) for k,v in groups.items()}
    return report


if __name__=='__main__':
    result=diagnostics(Path('../adaptive/fresh'))
    print(json.dumps(result,indent=2))
