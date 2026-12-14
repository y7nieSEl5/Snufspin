"""Compare identical masks and clocks across tracking trials. Export only aggregate metrics."""
from pathlib import Path
import json
import sys

from quiet_intervals import compare
from retention import evaluate, read_rows, index
from video_integrity import protect


def supplement(original,extra):
    """Keep frozen calls unchanged, add independent calls outside existing NMS windows."""
    if original['video_sha256']!=extra['video_sha256']:
        raise ValueError('Different source videos')
    hits = original['hits_s']
    added = [t for t in extra['hits_s'] if all(abs(t-v)>=.28 for v in hits)]
    return dict(original,hits_s=sorted(hits+added))


def summary(result):
    c = result['total']
    out = {k:c[k] for k in ['live_s','dead_s','unknown_s','removed_live_s','removed_dead_s',
           'removed_unknown_s','live_retained','dead_removed','rallies','split','whole_lost',
           'removed_hits','hits','calls','matched_50','matched_100','precision_100','recall_100',
           'precision_50','recall_50','endpoints','retained_endpoints','downtime_calls']}
    out['active_dead_removed'] = result['active_clips']['dead_removed']
    out['clips'] = {key:{k:row[k] for k in ('hits','calls','matched_50','matched_100',
                     'removed_live_s','removed_dead_s','removed_unknown_s')}
                     for key,row in result['clips'].items()}
    return out


def run(root, guarded):
    original = root/'reference'
    raw = index(read_rows(original/'proposed.jsonl'))
    safe = index(read_rows(guarded))
    labels = index(read_rows(root/'audit-final/masks.jsonl'))
    stalls = {k:r['stalled_s'] for k,r in safe.items()}
    if any(protect(raw[k],stalls[k])!=dict((a,b) for a,b in r.items() if a!='stalled_s')
           for k,r in safe.items()):
        raise ValueError('Guarded reference differs')
    def score(rows):
        return summary(evaluate(rows,labels))
    report = dict(frozen=score(raw),protected=score(safe))
    for name in ['1-filter','1-link','2-baseline','2-filter','2-link']:
        rows = index(read_rows(root/name/'proposed.jsonl'))
        report[name] = score({k:protect(row,stalls[k]) for k,row in rows.items()})
        # This is only a detection comparison, not an alternative cut policy.
        calls = score({k:supplement(raw[k],v) for k,v in rows.items()})
        report[name]['additive_hits'] = {k:calls[k] for k in
            ('calls','matched_50','matched_100','precision_100','recall_100','downtime_calls')}
        if name.endswith('link'):
            report[name+'-core'] = score(compare(original,root/name,stalls))
    for name in ('frozen','1-filter','1-link','2-baseline','2-filter','2-link'):
        audit = root/'audit-final' if name=='frozen' else root/name/'audit'
        events = json.loads((audit/'report.json').read_text())['events']
        report[name]['other_events'] = {k:v['total'] for k,v in events.items() if k!='detected_hit'}
    return report


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
