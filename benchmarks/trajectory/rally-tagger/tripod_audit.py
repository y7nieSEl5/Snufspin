"""Post-review diagnostics. Leave the frozen detector and trim predictions untouched."""
from pathlib import Path
import argparse
import json
from statistics import median

from annotate import blind_batch
from quiet_intervals import load, quiet_core
from retention import complement, evaluate, index, match_pairs, merge_ranges, plan, read_rows
from review_audit import labels_for
from tripod_score import score
from video_integrity import protect


def contact_gaps(quiet, hits, extra, stalls):
    """Consider only bounded gaps, keeping both quiet-core margins around any accepted event."""
    end = quiet['duration_s']
    if len(hits) < 2:
        return quiet
    keep = [[max(0,t-5),min(end,t+5)] for t in [*hits,*extra]]
    candidates = [[a,b] for a,b in complement(keep,end)
                  if min(hits)<a<b<max(hits) and b-a>=2.5]
    merged = merge_ranges(quiet['remove_s']+candidates)
    return protect(dict(quiet,remove_s=merged),stalls)


def replay(base, linked, labels, stalls, frame_events=None):
    raw,events = load(base)
    other,second = load(linked)
    def frames(folder):
        return index(read_rows(folder/'combined/v5b-real/B/events.jsonl'))
    first = frames(base) if frame_events is None else frame_events
    more = frames(linked)
    trials = {}
    for k in labels:
        row = raw[k]
        hits,props = events[k]
        safe = quiet_core(row,other[k],events[k],second[k],stalls[k])
        # Replay guard families individually using the original keep radii.
        arms = {'padding': plan(row,hits,props,False),
                'plus_motion': plan(row,hits,props,weak=False),
                'plus_proposals': plan(row,hits,props,motion=False),
                'both': plan(row,hits,props)}
        for name,proposal in arms.items():
            trials.setdefault(name,{})[k] = protect(proposal,stalls[k])
        trials.setdefault('quiet',{})[k] = safe
        # Exploratory only. Do not relax cuts on clips with no supporting path.
        if (hits and second[k][0] and
                min(len(row['samples']),len(other[k]['samples'])) >= 8):
            contacts = [h['time_s'] for h in hits+second[k][0]]
            extra = [e['time_s'] for f in (first[k],more[k])
                     for field in ('hits','bounces','nets') for e in f[field]]
            safe = contact_gaps(safe,contacts,extra,stalls[k])
        trials.setdefault('event_gaps',{})[k] = safe
    return {name:evaluate(pred,labels) for name,pred in trials.items()}


def timing(labels,events):
    errors = []
    counts = dict(missed=0,near_150=0,weak_100=0,unmatched=0,downtime=0,net=0,bounce=0)
    for k,r in labels.items():
        selected,peaks = events[k]
        hits = r['hits_s']
        calls = [h['time_s'] for h in selected]
        pairs = dict(match_pairs(hits,calls,.1))
        errors.extend(abs(hits[i]-calls[j])*1000 for i,j in pairs.items())
        for i,t in enumerate(hits):
            if i in pairs:
                continue
            counts['missed'] += 1
            if any(abs(c-t)<=.15 for j,c in enumerate(calls) if j not in pairs.values()):
                counts['near_150'] += 1
            elif any(p['reason']=='weak' and abs(p['peak_s']-t)<=.1 for p in peaks):
                counts['weak_100'] += 1
        for j,c in enumerate(calls):
            if j in pairs.values():
                continue
            counts['unmatched'] += 1
            counts['downtime'] += any(a<=c<b for a,b in r['downtime_s'])
            for kind in ('net','bounce'):
                counts[kind] += any(e['kind']==kind and abs(e['time_s']-c)<=.1 for e in r['events'])
    return dict(counts,median_matched_ms=median(errors) if errors else None)


def historical(validation):
    from feedback import sources
    from frame_score import reference
    labels = {}
    for source in sources.values():
        for r in read_rows(source):
            times = r['frame_times_s']
            end = 2*times[-1]-times[-2]
            dead = [[a,min(b,end)] for a,b in r['downtime_s']]
            labels[r['id']] = dict(interval_s=[0,end],live_s=list(complement(dead,end)),unknown_s=[],
                downtime_s=dead,hits_s=reference(r,'hit'),video_sha256=r['video_sha256'],
                approx_s=[e['time_s'] for e in r['events'] if e['kind']=='hit' and 'uncertain_s' in e])
    folder = validation/'regression'
    return replay(folder/'original',folder/'linked',labels,{k:[] for k in labels},
                  index(read_rows(Path('../feedback/v5b-real/B/events.jsonl'))))


def audit(root, session, validation):
    frozen = score(root,session)
    clips,_ = blind_batch(root/'tripod')
    rows = labels_for(clips,session,dict(revision=session['revision'],initial={},exclude_frames={}))
    # Revision 312 notes simultaneous balls in P1. Retain its full frozen report separately.
    if session['revision']!=312 or any(not r['complete'] or r['approx_s'] for r in rows.values()):
        raise ValueError('Expected the confirmed, unmasked tripod snapshot')
    labels = {k:rows[k] for k in ('p2','p3')}
    stalls = {r['id']:r['stalled_s'] for r in read_rows(root/'guarded.jsonl')}
    full = replay(root/'reference',root/'link',rows,stalls)
    trials = replay(root/'reference',root/'link',labels,stalls)
    for k in rows:
        if (full['quiet']['clips'][k]!=frozen['quiet']['clips'][k] or
                full['both']['clips'][k]!=frozen['guarded']['clips'][k]):
            raise ValueError('Frozen policy replay diverged')
    events = {}
    for name,table in frozen['events'].items():
        events[name] = {field:sum(table[k][field] for k in labels) for field in table['total']}
    masks = index(read_rows(validation/'audit-final/masks.jsonl'))
    old_stalls = {r['id']:r['stalled_s'] for r in read_rows(validation/'audit-final/guarded.jsonl')}
    stress = replay(validation/'reference',validation/'1-link',masks,old_stalls)
    return dict(events=events,timing=timing(labels,load(root/'reference')[1]),
                full_tripod=full,
                tripod=trials,prior_validation=stress,historical=historical(validation))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','session','validation'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.root,json.loads(args.session.read_text()),args.validation),
                     indent=2,allow_nan=False))
