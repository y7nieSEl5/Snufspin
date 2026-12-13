"""Paired scores on labeled intervals, including unchanged strict-fit checks."""
from collections import Counter
import json
from pathlib import Path
from statistics import median

from frame_score import reference, reviewed
from score import index, read_rows, match_pairs
from weak_summary import accurate_intervals


def evaluate(root, group, model):
    out=root/group/model
    path={'test': root.parent/'abcd/labeled/test.jsonl',
          'historical': root.parent/'candidates/historical.jsonl'}.get(group,root/group/'ref.jsonl')
    refs=index(read_rows(path))
    events=list(read_rows(out/'events.jsonl'))
    report={}
    strict=index(read_rows(out/'strict.jsonl'))
    for arm in ['strict','adaptive','global']:
        rows=index(read_rows(out/f'{arm}.jsonl'))
        assert rows.keys()==strict.keys()
        counts=Counter()
        if arm=='adaptive':
            for k, row in rows.items():
                if strict[k]['method']=='two_arc_ode' or 'bridged_gap_s' not in row:
                    assert row==strict[k], k
        gaps=[r['bridged_gap_s'] for r in rows.values() if 'bridged_gap_s' in r]
        counts['two_arc']=sum(r['method']=='two_arc_ode' for r in rows.values())
        counts['bridged']=len(gaps)
        if gaps:
            counts['median_gap_ms']=round(1000*median(gaps))
        if group!='fresh':
            eligible,separated,timed=accurate_intervals(refs,out,arm)
            if arm=='strict':
                old=timed
            counts.update(eligible=len(eligible),separated=len(separated),timed=len(timed),
                          gained=len(timed-old),lost=len(old-timed))
            for row in events:
                ref=refs[row['id']]
                truth=reference(ref,'bounce')
                hits=[h for h in row['hits'] if h['id'] in rows]
                calls=sorted(h['time_s']+rows[h['id']]['refined_bounce_s'] for h in hits
                             if rows[h['id']]['method']=='two_arc_ode')
                times=[t for t in calls if reviewed(ref,'bounce',t)]
                counts.update(scored_calls=len(times),references=len(truth),
                              matched_50=len(match_pairs(truth,times,.05)),
                              matched_100=len(match_pairs(truth,times,.10)))
        report[arm]=dict(counts)
    return report


if __name__=='__main__':
    result={group:{m:evaluate(Path('../adaptive'),group,m) for m in ('ball','v5b-real')}
            for group in ('test','historical','review','broadcast','fresh')}
    print(json.dumps(result,indent=2))
