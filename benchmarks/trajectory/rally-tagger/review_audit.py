"""Score a confirmed annotation snapshot with explicit, separately recorded review masks."""
import argparse
import json
from pathlib import Path

from annotate import blind_batch, review
from pilot import reviewed_labels
from retention import evaluate, index, match_pairs, read_rows, write, plan


def labels_for(clips, state, policy):
    if (state['revision'] != policy['revision'] or state['clips'].keys() != clips.keys()
            or state['videos'] != {k:c['video_sha256'] for k,c in clips.items()}):
        raise ValueError('Review revision, clips or sources changed')
    initial = policy['initial']
    exclude = policy['exclude_frames']
    if (set(initial) | set(exclude)) - clips.keys():
        raise ValueError('Unknown clip')
    rows = {}
    for k, clip in clips.items():
        draft = state['clips'][k]
        review(k, draft, clip)
        marks = list(draft['marks'])
        if k in initial:
            if initial[k] not in ('dead', 'unknown') or draft['done']:
                raise ValueError('Unexpected initial state')
            marks.append(dict(kind=initial[k], frame=0))
        elif not draft['done']:
            raise ValueError('Unreviewed draft')
        # Never infer live intervals from predicted or annotated hits.
        original = review(k, dict(done=True, marks=marks), clip)
        times = clip['times']
        for a,b in exclude.get(k, []):
            if not 0 <= a < b < len(times) or not any(
                    start <= a < b <= end for start,end in original['live_frames']):
                raise ValueError('Expected a gap within a live interval')
            marks.extend([dict(kind='unknown', frame=a),dict(kind='live', frame=b)])
        masked = review(k, dict(done=True, marks=marks), clip)
        row = reviewed_labels(k, masked, times)
        def intervals(spans):
            return [[times[a],times[b+1] if b+1<len(times) else row['interval_s'][1]] for a,b in spans]
        row.update(complete=not masked['unknown_frames'],video_sha256=clip['video_sha256'],live_s=intervals(masked['live_frames']),
                   unknown_s=intervals(masked['unknown_frames']),source_live_s=intervals(original['live_frames']),
                   approx_s=[times[e['frame']] for e in masked['events'] if e['kind']=='hit' and e.get('uncertain')])
        row['events'] = [dict(kind=e['kind'], time_s=times[e['frame']], uncertain=e.get('uncertain',False))
                         for e in masked['events'] if e['kind']!='note']
        rows[k] = row
    return rows


def compare(labels, folder):
    report = {}
    for source, kinds in [('ball/B',['hit']),('v5b-real/B',['hit','bounce','net']),('detected',['hit'])]:
        predictions = index(read_rows(folder/source/'events.jsonl'))
        if labels.keys()!=predictions.keys():
            raise ValueError('Incomplete event predictions')
        for kind in kinds:
            counts = {}
            for k,row in labels.items():
                events = [e for e in row['events'] if e['kind']==kind]
                uncertain = [e['time_s'] for e in events if e['uncertain']]
                def valid(t):
                    return (not any(a<=t<b for a,b in row['unknown_s'])
                            and all(abs(t-u)>.1 for u in uncertain))
                truth = [e['time_s'] for e in events if valid(e['time_s'])]
                calls = [e['time_s'] for e in predictions[k][kind+'s'] if valid(e['time_s'])]
                counts[k] = dict(labels=len(truth),calls=len(calls),
                                 matched_50=len(match_pairs(truth,calls,.05)),
                                 matched_100=len(match_pairs(truth,calls,.1)))
            counts['total'] = {field:sum(c[field] for c in counts.values()) for field in counts[k]}
            report[source+'_'+kind] = counts
    return report


def run(root, snapshot, policy, reference, dest):
    clips,_ = blind_batch(root/'validation')
    labels = labels_for(clips,json.loads(snapshot.read_text()),json.loads(policy.read_text()))
    pred = index(read_rows(reference/'proposed.jsonl'))
    tracks = index(read_rows(reference/'tracks.jsonl'))
    props = index(read_rows(reference/'combined/detected/proposals.jsonl'))
    hits = index(read_rows(reference/'combined/detected/events.jsonl'))
    simple = {k:plan(tracks[k],hits[k]['hits'],props[k]['proposals'],False) for k in labels}
    if any(plan(tracks[k],hits[k]['hits'],props[k]['proposals'])!=pred[k] for k in labels):
        raise ValueError('Could not reproduce proposed cuts')
    out = dict(guarded=evaluate(pred,labels), padding=evaluate(simple,labels),
               events=compare(labels,reference/'combined'))
    dest.mkdir()
    write(dest/'masks.jsonl',labels.values())
    (dest/'report.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','snapshot','policy','reference','dest'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
