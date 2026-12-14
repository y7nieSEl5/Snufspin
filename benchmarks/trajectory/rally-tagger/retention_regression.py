"""Replay old intervals as a diagnostic only. Some starts were inferred from hits."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from detect_contacts import export
from feedback import sources
from frame_score import reference
from retention import evaluate, complement, plan
from score import index, read_rows


def run():
    base = Path('../feedback')
    tracks = index(read_rows(base/'B.jsonl'))
    truth = {}
    for source in sources.values():
        for r in read_rows(source):
            key = r['id']
            times = r['frame_times_s']
            end = 2*times[-1]-times[-2]
            dead = [[a,min(b,end)] for a,b in r['downtime_s']]
            truth[key] = dict(interval_s=[0,end],live_s=list(complement(dead,end)),unknown_s=[],
                              downtime_s=dead,hits_s=reference(r,'hit'),
                              approx_s=[e['time_s'] for e in r['events']
                                        if e['kind']=='hit' and 'uncertain_s' in e],
                              video_sha256=r['video_sha256'])
            tracks[key]['video_sha256']=r['video_sha256']
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)/'detected'
        export(base,dest)
        events = index(read_rows(dest/'events.jsonl'))
        proposals = index(read_rows(dest/'proposals.jsonl'))
        results = {}
        for guard in (False,True):
            predictions = {k:plan(row,events[k]['hits'],proposals[k]['proposals'],guard)
                           for k,row in tracks.items()}
            results['guarded' if guard else 'hits_only'] = evaluate(predictions,truth)
        return results


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
