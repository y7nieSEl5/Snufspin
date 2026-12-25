"""Compare isolated recording predictions with the saved heuristic baseline."""
from collections import Counter
import json

from .motion import OUT, CLASSES


def metrics(rows, task, system):
    labels = CLASSES[task]
    pairs = Counter((r['truth'][task], r[system][task]) for r in rows if r['truth'][task] is not None)
    counts = {}
    for label in labels:
        actual = sum(n for (a, _), n in pairs.items() if a == label)
        predicted = sum(n for (_, p), n in pairs.items() if p == label)
        tp = pairs[label, label]
        counts[str(label)] = dict(actual=actual, predicted=predicted, correct=tp,
                                  f1=2*tp/(actual+predicted) if actual else None)
    f1 = [v['f1'] for v in counts.values() if v['actual']]
    return dict(n=pairs.total(), answered=sum(n for (_, p), n in pairs.items() if p is not None),
                correct=sum(v['correct'] for v in counts.values()),
                macro_f1=sum(f1)/len(f1) if f1 else None, classes=counts)


def main():
    with (OUT / 'predictions.jsonl').open() as f:
        rows = list(map(json.loads, f))
    for r in rows:
        r['fill'] = dict(wing=r['heuristic']['wing'] or r['model']['wing'])
    parts = {'development': [r for r in rows if r['split'] == 'train'],
             'test': [r for r in rows if r['split'] == 'test'],
             'blind': [r for r in rows if r['blind']]}
    report = {}
    for name, part in parts.items():
        report[name] = {}
        for task in CLASSES:
            report[name][task] = {}
            for system in (('heuristic', 'model', 'fill') if task == 'wing' else ('heuristic', 'model')):
                m = metrics(part, task, system)
                report[name][task][system] = m
                print(name, task, system, m['correct'], m['answered'], m['n'],
                      round(m['macro_f1'],3) if m['macro_f1'] is not None else '-',
                      [(k,v['correct'],v['predicted'],v['actual']) for k,v in m['classes'].items()])
    (OUT / 'metrics.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
