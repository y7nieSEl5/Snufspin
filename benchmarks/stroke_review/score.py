"""Report coverage, errors and abstentions on reviewed attributes only."""
from collections import Counter
from .review import records


def score(rows, field):
    counts = Counter()
    for r in rows:
        if r['status'] != 'valid':
            continue
        truth = r['result'][field]
        if truth is None:
            continue
        pred = r['prediction'][field]
        if field == 'style' and r['prediction']['family'] != r['result']['family']:
            pred = None
        counts[truth, pred] += 1
    known = counts.total()
    answered = sum(n for (_, pred), n in counts.items() if pred is not None)
    correct = sum(n for (truth, pred), n in counts.items() if truth == pred)
    return known, answered, correct, counts


if __name__ == '__main__':
    data = list(records().values())
    print('Review status', Counter(x['status'] for x in data))
    for split in ('train', 'test'):
        for blind in (False, True):
            rows = [r for r in data if r['split'] == split and r['blind'] == blind]
            if not rows:
                continue
            print(split, 'blind' if blind else 'assisted')
            for attr in ('family', 'wing', 'style'):
                n, a, c, conf = score(rows, attr)
                print(f'{attr}   known {n}   answered {a}   correct {c}')
                for (truth, pred), count in conf.most_common():
                    print(f'  {truth} predicted as {pred or "unknown"}   {count}')
