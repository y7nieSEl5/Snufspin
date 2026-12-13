"""Reproduce the final hit comparison on the same shots and reviewed clocks."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from detect_contacts import export
from feedback import sources
from frame_score import score, reference, reviewed
from score import index, read_rows, match_pairs
from reproject import write


def measure(ref,dest):
    result = score(ref,dest,None)
    def keep(row):
        return dict(hit=row['hit'],shots=row['shot_intervals'],downtime=row['downtime_hit_calls'])
    return dict(total=keep(result['aggregate']),clips={k:keep(v) for k,v in result['per_clip'].items()})


def matched(ref,dest):
    events = index(read_rows(dest/'events.jsonl'))
    result = set()
    for row in read_rows(ref):
        k = row['id']
        calls = [h['time_s'] for h in events[k]['hits'] if reviewed(row,'hit',h['time_s'])]
        result.update((k,i) for i,_ in match_pairs(reference(row,'hit'),calls,.1))
    return result


def report(folder,ref,evidence_path):
    evidence = {(d['id'],d['time_s']):d for d in read_rows(evidence_path)}
    with TemporaryDirectory() as tmp:
        paths = {m:folder/m/'B' for m in ['ball','v5b-real']}
        for name,gates,threshold in [('fusion',None,.45),('checked',evidence,.45),
                                     ('lower',None,.40),('higher',None,.50)]:
            paths[name] = Path(tmp)/name
            export(folder,paths[name],gates,threshold)
        result = {}
        for name,dest in paths.items():
            item = result[name] = measure(ref,dest)
            pairs = matched(ref,dest)
            for m in ['ball','v5b-real','fusion']:
                old = matched(ref,paths[m])
                item[m] = dict(gained=len(pairs-old),lost=len(old-pairs))
        return result


if __name__=='__main__':
    root = Path(sys.argv[1])
    with TemporaryDirectory() as tmp:
        ref = Path(tmp)/'eval.jsonl'
        write(ref,(row for p in sources.values() for row in read_rows(p)))
        result = dict(evaluation=report(Path('../feedback'),ref,root/'eval/evidence.jsonl'),
                      development=report(root,Path('../adaptive/review/ref.jsonl'),root/'dev/evidence.jsonl'))
        print(json.dumps(result,indent=2))
