"""Score filtered calls and fitted bounces against an assisted rally review."""
import argparse
from collections import Counter
import json
from pathlib import Path


def matches(predictions, marks, tolerance=.1):
    """Earliest feasible pairing gives maximum cardinality on a single clock."""
    times = iter(sorted(predictions))
    t = next(times, None)
    count = 0
    for mark in sorted(marks):
        while t is not None and t < mark - tolerance:
            t = next(times, None)
        if t is not None and t <= mark + tolerance:
            count += 1
            t = next(times, None)
    return count


def separated(predictions, marks, downtime, tolerance=.1):
    """Maximize one-to-one matches, then minimize total absolute error."""
    calls = sorted(predictions)
    truth = sorted(marks)
    previous = [(0, 0., ())] * (len(calls)+1)
    for i, t in enumerate(truth):
        row = [(0, 0., ())]
        for j, u in enumerate(calls):
            best = max(previous[j+1], row[-1])
            if abs(t-u) <= tolerance:
                n, cost, pairs = previous[j]
                best = max(best, (n+1, cost-abs(t-u), pairs+((i, j),)))
            row.append(best)
        previous = row
    pairs = dict(previous[-1][2])
    eligible = [i for i, (a, b) in enumerate(zip(truth, truth[1:]))
                if not any(a < stop and start < b for start, stop in downtime)]
    return len(eligible), sum(i in pairs and pairs.get(i+1) == pairs[i]+1 for i in eligible)


def score(events, results, review, *, replay=False):
    if events['id'] != review['key'] or events.get('video_sha256', review['sha256']) != review['sha256']:
        raise ValueError('event and review recording mismatch')
    hits = events['hits']
    if len({h['id'] for h in hits}) != len(hits):
        raise ValueError('duplicate hit ID')
    physics = {f['id']: f for f in results}
    if replay:
        from snufspin.shot_classification import replay_hits
        hits = replay_hits(hits, physics)
    counts = Counter()
    bounces = []
    for h in hits:
        t = h['time_s']
        fit = physics[h['id']]
        resolved = fit['method'] != 'unresolved'
        counts['resolved'] += resolved
        counts['downtime_calls'] += any(a <= t <= b for a, b in review['downtime'])
        counts['deep_downtime_fits'] += resolved and any(a+.5 <= t <= b-.5 for a, b in review['downtime'])
        if fit['refined_bounce_s'] is not None:
            bounces.append(t + fit['refined_bounce_s'])
        bounces.extend(t + b['time_s'] for b in fit.get('additional_bounces', ()))
    for kind, times in [('hit', [h['time_s'] for h in hits]), ('bounce', bounces)]:
        marks = [m['time'] for m in review['marks'] if m['kind'] == kind]
        counts[kind + '_predictions'] = len(times)
        counts[kind + '_marks'] = len(marks)
        counts[kind + '_matches'] = matches(times, marks)
        if kind == 'hit':
            counts['hit_matches_50ms'] = matches(times, marks, .05)
            counts['eligible_pairs'], counts['separated_pairs'] = separated(times, marks, review['downtime'])
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--replay', action='store_true', help='score the calls and bounces shown in the overlay')
    parser.add_argument('runs', type=Path, nargs='+')
    args = parser.parse_args()
    reviews = {r['key']: r for r in json.loads(args.review.read_text())}
    report = {}
    total = Counter()
    for run in args.runs:
        events = json.loads((run / 'events.jsonl').read_text())
        key = events['id']
        if key in report:
            parser.error(f'duplicate recording {key}')
        with (run / 'physics.jsonl').open() as stream:
            report[key] = score(events, map(json.loads, stream), reviews[key], replay=args.replay)
        total.update(report[key])
    print(json.dumps(dict(recordings=report, total=total), indent=2))


if __name__ == '__main__':
    main()
