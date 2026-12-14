"""Collect aggregate measurements without distributing footage, tracks or annotations."""
from pathlib import Path
import json
import sys

from frame_score import reference, reviewed
from score import index, read_rows, match_pairs


def compare_hits(truth, events):
    matched = set()
    counts = {}
    for k,row in truth.items():
        labels = reference(row,'hit')
        calls = [h['time_s'] for h in events[k]['hits'] if reviewed(row,'hit',h['time_s'])]
        pairs = match_pairs(labels,calls,.1)
        matched.update((k,i) for i,_ in pairs)
        if labels or calls:
            counts[k] = [len(labels),len(calls),len(pairs)]
    return matched,counts


def report(root):
    out = {}
    base = root/'results'
    truth = {k:index(read_rows(base/f'{k}.jsonl')) for k in ['validation','historical']}
    original = index(read_rows(base/'current/detected/events.jsonl'))
    for name in ('current','control','light','aux'):
        m = json.loads((base/name/'metrics.json').read_text())
        result = dict(sha256=m['sha256'])
        if name!='current':
            for k in ('binary','stage','v3','inputs'):
                if result['sha256'][k]!=out['current']['sha256'][k]:
                    raise ValueError(f'Different {k} in {name}')
            result['pretrain'] = json.loads((root/(name+'-pre')/'tagger.json').read_text())
            result['finetune'] = json.loads((root/name/'tagger.json').read_text())
        events = index(read_rows(base/name/'detected/events.jsonl'))
        proposals = index(read_rows(base/name/'detected/proposals.jsonl'))
        for split,rows in truth.items():
            old,_ = compare_hits(rows,original)
            new,clips = compare_hits(rows,events)
            metrics = m[split]
            if len(new)!=metrics['hit']['100ms']['matched']:
                raise ValueError('Contact counts differ')
            # Proposal coverage is an upper bound for this unshifted peak set only.
            peak_coverage = sum(len(match_pairs(reference(row,'hit'),
                [h['peak_s'] for h in proposals[k]['proposals'] if reviewed(row,'hit',h['peak_s'])],.1))
                for k,row in rows.items())
            result[split] = dict(raw_peak_matches=peak_coverage,hits=metrics['hit'],intervals=metrics['shot_intervals'],
                downtime=metrics['downtime_hit_calls'],matched_reconstruction=metrics['matched_methods'],
                matched_without_detection=metrics['matched_hits_without_observation'],
                frame_hits=m[split+'_frame']['hit']['100ms'],
                frame_bounces=m[split+'_frame']['bounce']['100ms'],
                gained=len(new-old),lost=len(old-new),by_clip=clips)
        result['guarded'] = {k:m['retention'][k] for k in
            ('live_retained','dead_removed','removed_hits','whole_lost','split','retained_endpoints',
             'missed_opening','missed_middle','missed_closing') if k in m['retention']}
        result['guarded']['active_dead_removed'] = m['active_dead_removed']
        if name in ('light','aux'):
            result['flight'] = json.loads((root/f'{name}-state.json').read_text())
        if name!='control':
            metrics = json.loads((root/f'syn-{name}.json').read_text())['aggregate']
            result['synthetic_frame'] = {k:metrics[k] for k in ('hit','bounce','shot_intervals')}
        out[name] = result
    return out


if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1])),indent=2))
