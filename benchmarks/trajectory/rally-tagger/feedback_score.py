"""Paired hit preservation and physical fit metrics, including per-clip counts."""
from pathlib import Path
import json
import sys

from feedback import sources
from frame_score import reference, reviewed, reviewed_interval
from score import index, match_pairs, read_rows
from weak_summary import accurate_intervals


def evaluate(folder,model):
    refs = {k:v for p in sources.values() for k,v in index(read_rows(p)).items()}
    groups = {s:list(index(read_rows(p))) for s,p in sources.items()}
    groups['all'] = list(refs)
    groups.update({k:[k] for k in refs})
    report = {}
    base = folder/model
    for arm in 'ABCD':
        dst = base/arm
        events = index(read_rows(dst/'events.jsonl'))
        shots = index(read_rows(dst/'shots.jsonl'))
        assert shots.keys()==index(read_rows(dst/'physics.jsonl')).keys()
        assert events.keys()==refs.keys()
        eligible,_,timed = accurate_intervals(refs,dst,'physics')
        match = {50:set(),100:set()}
        data = {}
        for k,r in refs.items():
            truth = reference(r,'hit')
            hits = sorted((h for h in events[k]['hits'] if reviewed(r,'hit',h['time_s'])),
                          key=lambda h:h['time_s'])
            calls = [h['time_s'] for h in hits]
            for ms in match:
                pairs = dict(match_pairs(truth,calls,ms/1000))
                match[ms].update((k,i) for i in pairs)
            valid = [i for i,(a,b) in enumerate(zip(truth,truth[1:])) if reviewed_interval(r,a,b)]
            sep = sum(i in pairs and pairs.get(i+1)==pairs[i]+1 and hits[pairs[i]]['id'] in shots
                      for i in valid)
            data[k] = dict(truth=len(truth),calls=len(calls),intervals=len(valid),separated=sep,
                           downtime=sum(any(a<=t<b for a,b in r['downtime_s']) for t in calls),
                           one_bounce=sum(key==k for key,_ in eligible),
                           timed=sum(key==k for key,_ in timed))
        if arm=='B':
            control = match
        report[arm] = {}
        for group,keys in groups.items():
            result = {field:sum(data[k][field] for k in keys) for field in data[keys[0]]}
            for ms,s in match.items():
                n = sum(k in keys for k,_ in s)
                result[str(ms)] = dict(matches=n,precision=n/result['calls'] if result['calls'] else None,
                    recall=n/result['truth'] if result['truth'] else None)
                if arm in 'CD':
                    result[str(ms)].update(lost=sum(k in keys for k,_ in control[ms]-s),
                                           gained=sum(k in keys for k,_ in s-control[ms]))
            report[arm][group] = result
        if arm in 'CD':
            report[arm]['edits'] = json.loads((base/f'{arm}.json').read_text())
    return report


if __name__=='__main__':
    print(json.dumps({m:evaluate(Path(sys.argv[1]),m) for m in ('ball','v5b-real')},indent=2))
