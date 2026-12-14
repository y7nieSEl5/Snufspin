"""Non-destructive offline trim predictions and independent interval evaluation."""
from collections import Counter
import argparse
import json
import math
from pathlib import Path
from score import read_rows, index, merge_ranges, match_pairs
from reproject import write


def complement(spans,end):
    cursor = 0.
    for a,b in merge_ranges(spans):
        if cursor<a:
            yield [cursor,a]
        cursor = max(cursor,b)
    if cursor<end:
        yield [cursor,end]


def overlap(interval,cuts):
    a,b = interval
    return sum(max(0.,min(b,y)-max(a,x)) for x,y in cuts)


def plan(row,hits,proposals,guard=True,*,motion=True,weak=True):
    clock = row['frame_times_s']
    end = 2*clock[-1]-clock[-2]
    protected = []
    def keep(t,radius):
        protected.append([max(0,t-radius),min(end,t+radius)])
    for h in hits:
        keep(h['time_s'],2.5)
    samples = row['samples']
    # Detector outages cannot distinguish a dead ball from missing video evidence.
    if len(samples)<8 or not hits and not proposals:
        protected.append([0,end])
    if guard and weak:
        for h in proposals:
            if h['score']>=.4 or h['observation_s'] is not None:
                keep(h['time_s'],1.5)
    if guard and motion:
        width = row['camera']['image_size_px'][0]
        for a,b,c in zip(samples,samples[1:],samples[2:]):
            dt = c['time_s']-a['time_s']
            if dt<=.18 and math.dist(c['pixel'],a['pixel'])/width>=.004:
                keep(b['time_s'],1.25)
    # Leave brief inactivity intact, even at the edges of the clip.
    cuts = [[a,b] for a,b in complement(protected,end) if b-a>=2.5]
    return dict(id=row['id'],video_sha256=row.get('video_sha256'),duration_s=end,
                remove_s=cuts,keep_s=list(complement(cuts,end)),hits_s=[h['time_s'] for h in hits])


def predict(tracks,directory,dest):
    events = index(read_rows(directory/'events.jsonl'))
    props = index(read_rows(directory/'proposals.jsonl'))
    rows = index(read_rows(tracks))
    if rows.keys()!=events.keys() or events.keys()!=props.keys():
        raise ValueError('Mismatched predictions and tracks')
    write(dest,(plan(row,events[k]['hits'],props[k]['proposals']) for k,row in rows.items()))


def measure(row,labels):
    if row['video_sha256']!=labels['video_sha256'] or abs(row['duration_s']-labels['interval_s'][1])>.0001:
        raise ValueError('Wrong clip or clock')
    cuts = row['remove_s']
    end = row['duration_s']
    spans = sorted(labels['live_s']+labels['downtime_s']+labels['unknown_s'])
    if (not spans or spans[0][0]!=0 or abs(spans[-1][1]-end)>.0001 or
            any(not 0<=a<b for a,b in spans) or
            any(abs(x[1]-y[0])>1e-6 for x,y in zip(spans,spans[1:]))):
        raise ValueError('Review intervals must partition the clip')
    if cuts!=merge_ranges(cuts) or any(not 0<=a<b<=end for a,b in cuts):
        raise ValueError('Invalid removal intervals')
    live = merge_ranges(labels['live_s'])
    # An explicitly masked outage does not create a new rally or new endpoints.
    groups = merge_ranges(labels.get('source_live_s',live))
    dead = labels['downtime_s']
    if (any(overlap(g,dead)>1e-7 or overlap(g,live)<=0 for g in groups)
            or any(abs(overlap(span,groups)-(span[1]-span[0]))>1e-7 for span in live)):
        raise ValueError('Inconsistent live groups')
    unknown = labels['unknown_s']
    def inside(t,spans):
        return any(a<=t<b for a,b in spans)
    def kept(t):
        return not inside(t,cuts)
    def scoreable(t):
        return not inside(t,unknown) and all(abs(t-u)>.1 for u in labels.get('approx_s',[]))
    hits = sorted(t for t in labels['hits_s'] if scoreable(t))
    calls = sorted(t for t in row['hits_s'] if scoreable(t))
    pairs = dict(match_pairs(hits,calls,.1))
    c = Counter(live_s=0.,dead_s=0.,unknown_s=0.,removed_live_s=0.,removed_dead_s=0.,
                removed_unknown_s=0.,rallies=len(groups),whole_lost=0,split=0,partial=0,
                endpoints=0,retained_endpoints=0,hits=len(hits),calls=len(calls),
                matched_50=len(match_pairs(hits,calls,.05)),matched_100=len(pairs),
                downtime_calls=sum(inside(t,dead) for t in calls),removed_hits=sum(not kept(t) for t in hits))
    for name,spans in [('live',live),('dead',dead),('unknown',unknown)]:
        for a,b in spans:
            c[name+'_s'] += b-a
            c['removed_'+name+'_s'] += overlap((a,b),cuts)
    for a,b in groups:
        duration = overlap((a,b),live)
        pieces = [(max(a,x),min(b,y)) for x,y in cuts if x<b and a<y]
        lost = sum(overlap(piece,live) for piece in pieces)
        c['whole_lost'] += lost>=duration-1e-7
        c['partial'] += 1e-7<lost<duration-1e-7
        c['split'] += any(a<x<y<b and overlap((x,y),live)>1e-7 for x,y in pieces)
        ids = [i for i,t in enumerate(hits) if a<=t<b]
        if ids:
            for i in {ids[0],ids[-1]}:
                c['endpoints']+=1
                c['retained_endpoints']+=kept(hits[i])
            for i in ids:
                if i not in pairs:
                    role = 'single' if len(ids)==1 else 'opening' if i==ids[0] else 'closing' if i==ids[-1] else 'middle'
                    c['missed_'+role]+=1
                    c['cut_'+role]+=not kept(hits[i])
    return c


def summary(counts):
    out = dict(counts)
    for name,a,b in [('precision_50','matched_50','calls'),('recall_50','matched_50','hits'),
                     ('live_retained','removed_live_s','live_s'),('dead_removed','removed_dead_s','dead_s'),
                     ('endpoints_retained','retained_endpoints','endpoints'),
                     ('precision_100','matched_100','calls'),('recall_100','matched_100','hits')]:
        ratio = counts[a]/counts[b] if counts[b] else None
        out[name] = 1-ratio if ratio is not None and name=='live_retained' else ratio
    return out


def evaluate(pred,labels):
    if not labels or labels.keys()!=pred.keys():
        raise ValueError('Review the full split before scoring')
    per = {k:measure(pred[k],r) for k,r in labels.items()}
    total = Counter()
    for c in per.values():
        total.update(c)
    active = Counter()
    for c in per.values():
        if c['live_s']>0:
            active.update(c)
    return dict(total=summary(total),active_clips=summary(active),clips={k:summary(c) for k,c in per.items()})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    make = sub.add_parser('predict')
    for key in ['tracks','detected','output']:
        make.add_argument(key,type=Path)
    check = sub.add_parser('score')
    for key in ['predictions','labels']:
        check.add_argument(key,type=Path)
    args = parser.parse_args()
    if args.action=='predict':
        predict(args.tracks,args.detected,args.output)
    else:
        print(json.dumps(evaluate(index(read_rows(args.predictions)),index(read_rows(args.labels))),indent=2))
