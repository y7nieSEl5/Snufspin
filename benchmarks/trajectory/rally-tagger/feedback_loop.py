"""Conservative single and repeated frozen-physics feedback before re-tagging."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

from feedback import cache, physics, tag
from reproject import choose, distinct, index, project, queries, read_rows, write
from weak_recovery import pick, weak_only


def decision(current, strong, weak, xy, motion, confidence, two_arc):
    if xy is None or motion is None:
        return 'skip',current
    new = choose(strong,current,xy)
    if new is not None and math.dist(new,motion)<=12:
        return 'strong',new
    if confidence<.45:
        new = pick(weak,xy,current,motion)
        if new is not None:
            return 'weak',new
    if (two_arc and current is not None and confidence<.2 and
            math.dist(motion,xy)<=6 and min(math.dist(p,current) for p in (motion,xy))>35):
        return 'drop',None
    return 'skip',current


def step(folder,model,gpu,arm,previous):
    base = folder/model
    src = base/previous
    inputs = index(read_rows((folder if previous=='B' else base)/f'{previous}.jsonl'))
    events = index(read_rows(src/'events.jsonl'))
    shots = index(read_rows(src/'shots.jsonl'))
    original = index(read_rows(src/'physics.jsonl'))
    todo,meta,counts,points = [],{}, {},{}
    for k,row in inputs.items():
        times = row['frame_times_s']
        ids = {t:i for i,t in enumerate(times)}
        path = points[k] = {ids[p['time_s']]:p['pixel'] for p in row['samples']}
        stats = counts[k] = Counter()
        if not events[k]['hits']:
            continue
        raw = json.loads((cache/f'{k}.json').read_text())
        size = row['camera']['image_size_px']
        weak = [weak_only(w,s) for w,s in zip(raw['weak'],raw['blobs'],strict=True)]
        all_peaks = [w+s for w,s in zip(weak,raw['blobs'])]
        contacts = [h['time_s'] for a in 'ABCD'[:'ABCD'.index(arm)]
                    for h in index(read_rows(base/a/'events.jsonl'))[k]['hits']]
        for h in events[k]['hits']:
            sid = h['id']
            if sid not in shots:
                continue
            shot = shots[sid]
            conf = {d['time_s']:v for d,v in zip(shot['input']['detections'],
                                                original[sid]['confidence'],strict=True)}
            for q,(_,t,obs,_,motion) in queries(shot,h['time_s'],times,all_peaks,
                                                Counter(),check_single=True):
                f = q['input']['score_frames'][0]['frame']
                if motion is None or any(abs(times[f]-c)<=.1 for c in contacts):
                    continue
                current = path.get(f)
                confidence = conf.get(t,0.)
                if current is not None and math.dist(current,motion)<8:
                    continue
                def close(peaks):
                    return [p for p in peaks if math.dist(motion,p[:2])<=12 and
                            all(0<=x<n for x,n in zip(p[:2],size))]
                strong = distinct(close(raw['blobs'][f]),size)
                low = close(weak[f])
                if not strong and not (low and confidence<.45) and not (
                        obs is not None and confidence<.2 and math.dist(current,motion)>35):
                    continue
                todo.append(q)
                meta[q['id']] = k,f,current,strong,low,motion,confidence
                stats['queries']+=1
    if todo:
        source = base/f'{arm}-queries.jsonl'
        result = base/f'{arm}-fits.jsonl'
        write(source,todo)
        physics(gpu,source,result)
        fits = index(read_rows(result))
        assert fits.keys()==meta.keys()
        touched = set()
        for ident,(k,f,current,strong,low,motion,confidence) in meta.items():
            fit = fits[ident]
            if not fit['samples']:
                continue
            xy = project(inputs[k]['camera'],fit['samples'][0]['position_m'])
            how,new = decision(current,strong,low,xy,motion,confidence,fit['method']=='two_arc_ode')
            if how=='skip':
                continue
            assert (k,f) not in touched
            touched.add((k,f))
            if new is None:
                del points[k][f]
                counts[k]['drop']+=1
            else:
                points[k][f]=new
                counts[k][how+('_add' if current is None else '_swap')]+=1
    for k,row in inputs.items():
        row['samples']=[dict(time_s=row['frame_times_s'][i],pixel=p) for i,p in sorted(points[k].items())]
    (base/f'{arm}.json').write_text(json.dumps(counts))
    write(base/f'{arm}.jsonl',inputs.values())
    print(arm,counts,flush=True)
    tag(folder,model,gpu,arm)


if __name__=='__main__':
    for arm,previous in [('C','B'),('D','C')]:
        step(Path(sys.argv[1]),sys.argv[2],sys.argv[3],arm,previous)
