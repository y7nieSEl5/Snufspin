"""Aggregate event, fit and paired timing diagnostics without publishing tracks."""
from collections import Counter
import json
from pathlib import Path

from frame_score import reference, reviewed_interval, reviewed
from score import index, match_pairs, read_rows
from track_paths import associate, distinct
from weak_recovery import weak_only


def accurate_intervals(refs, folder, arm):
    fits = index(read_rows(folder/f'{arm}.jsonl'))
    accurate, separated, eligible = set(), set(), set()
    for row in read_rows(folder/'events.jsonl'):
        k = row['id']
        ref = refs[k]
        contacts = reference(ref, 'hit')
        hits = sorted((h for h in row['hits'] if reviewed(ref, 'hit', h['time_s'])),
                      key=lambda h: h['time_s'])
        pairs = dict(match_pairs(contacts, [h['time_s'] for h in hits], .10))
        for i, (a, b) in enumerate(zip(contacts, contacts[1:])):
            marks = [t for t in reference(ref, 'bounce') if a < t < b]
            if len(marks) != 1 or not reviewed_interval(ref, a, b):
                continue
            eligible.add((k, i))
            if i not in pairs or pairs.get(i+1) != pairs[i]+1:
                continue
            h = hits[pairs[i]]
            if h['id'] not in fits:
                continue
            separated.add((k, i))
            fit = fits[h['id']]
            if fit['method'] == 'two_arc_ode' and abs(h['time_s']+fit['refined_bounce_s']-marks[0]) <= .10:
                accurate.add((k, i))
    return eligible, separated, accurate


def flags(cache):
    refs = index(read_rows(Path('../abcd/labeled/train.jsonl')))
    result = {}
    for key, frames in [('train1', [4169]), ('train2', [2560, 4782]), ('train4', [582])]:
        clip = json.loads((cache/f'{key}.json').read_text())
        ref = refs[key]
        assert clip['video_sha256'] == ref['video_sha256']
        times, size = ref['frame_times_s'], ref['camera']['image_size_px']
        old = {int(i):xy for i,xy in clip['selected'].items() if int(i)<len(times)}
        new = associate(times, clip['blobs'][:len(times)], old, size)
        for i in frames:
            near = range(i-15, i+16)
            blobs = clip['blobs'][i]
            weak = weak_only(clip['weak'][i], blobs)
            result[f'{key}-{i}'] = dict(strong=len(distinct(blobs, size)), weak=len(distinct(weak, size)),
                added=sum(j in new and j not in old for j in near),
                dropped=sum(j in old and j not in new for j in near),
                moved=sum(j in new and j in old and new[j] != old[j] for j in near))
    return result


def summarize(cache, split):
    path = Path('../abcd/labeled/test.jsonl' if split=='test' else '../candidates/historical.jsonl')
    refs = index(read_rows(path))
    report = dict(tracks=json.loads((cache/f'{split}.json').read_text()))
    for m in ['ball', 'v5b-real']:
        reference_set = None
        for mode in ['original', 'path']:
            folder = cache/f'eval-{mode}-{m}-{split}'
            metrics = json.loads((folder/'metrics.json').read_text())
            for arm in ['control', 'weak']:
                eligible, separated, accurate = accurate_intervals(refs, folder, arm)
                if reference_set is None:
                    reference_set = accurate
                metrics[arm]['single_bounce'] = dict(eligible=len(eligible), separated=len(separated),
                    accurate=len(accurate), gained=len(accurate-reference_set), lost=len(reference_set-accurate))
                fits = read_rows(folder/f'{arm}.jsonl')
                metrics[arm]['fallback_reasons'] = dict(Counter(
                    fit['reason'] for fit in fits if fit['reason']))
            report[f'{mode}-{m}'] = metrics
        for mode in ('drop', 'drop-swap'):
            path = cache/f'{mode}-{m}-{split}'/'ablation.json'
            metrics = json.loads(path.read_text())
            report[f'{mode}-{m}'] = {k: metrics[k] for k in (
                'hit', 'shot_intervals', 'single_bounce', 'matched_methods', 'downtime_hit_calls')}
    return report


if __name__ == '__main__':
    cache = Path('../weak')
    report = {split:summarize(cache, split) for split in ('test','historical')}
    report['notes'] = flags(cache)
    print(json.dumps(report, indent=2, allow_nan=False))
