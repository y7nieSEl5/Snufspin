"""Event matching audit with no labels used for proposal generation."""
from collections import Counter
from pathlib import Path
import json

from frame_score import peaks, reference, reviewed
from score import index, match_pairs, read_rows
from feedback import sources


def audit(folder, refs):
    calls = {m:index(read_rows(folder/m/'B/events.jsonl')) for m in ('ball','v5b-real')}
    scores = index(read_rows(folder/'v5b-real/B/frames.jsonl'))
    result = Counter()
    for key,r in refs.items():
        truth = reference(r,'hit')
        tracks = [sorted(h['time_s'] for h in c[key]['hits'] if reviewed(r,'hit',h['time_s']))
                  for c in calls.values()]
        result['truth'] += len(truth)
        for name,track,other in zip(('v3','v5'),tracks,tracks[::-1]):
            matched = dict(match_pairs(truth,track,.1))
            for i,t in enumerate(truth):
                if i in matched:
                    continue
                result[name+'_miss'] += 1
                if any(abs(t-x)<=.1 for x in other):
                    result[name+'_covered_by_other'] += 1
                elif any(abs(t-x)<=.2 for x in track):
                    result[name+'_near_miss'] += 1
            for j,t in enumerate(track):
                if j in matched.values():
                    continue
                result[name+'_false'] += 1
                if any(a<=t<b for a,b in r['downtime_s']):
                    result[name+'_false_downtime'] += 1
                if any(abs(t-x)<=.12 for x in other):
                    result[name+'_false_shared'] += 1
        pool = sorted(set(tracks[0]+tracks[1]))
        result['union'] += len(match_pairs(truth,pool,.1))
        for threshold in (.2,.1,.05):
            extra = [t for t,_ in peaks(scores[key],0,threshold)]
            result[str(threshold)] += len(match_pairs(truth,sorted(set(pool+extra)),.1))
    return dict(result)


if __name__=='__main__':
    print(json.dumps({k:audit(Path('../feedback'),index(read_rows(p))) for k,p in sources.items()},indent=2))
