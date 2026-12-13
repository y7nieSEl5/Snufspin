"""Re-batch every shot in original order and check against the partial refits."""
import argparse
from pathlib import Path
from reproject import fit, read_rows, index
from weak_summary import accurate_intervals
from frame_score import score


def check(split, gpu):
    ref = Path('../abcd/labeled/test.jsonl' if split=='test' else '../candidates/historical.jsonl')
    refs = index(read_rows(ref))
    for mode in ['original', 'path']:
        for model in ['ball', 'v5b-real']:
            root = Path('../weak')/f'eval-{mode}-{model}-{split}'
            shots = index(read_rows(root/'shots.jsonl'))
            for row in read_rows(root/'changed-inputs.jsonl'):
                key = row['id'].split(':')[1]
                shots[key] = dict(row, id=key)
            args = argparse.Namespace(output=root, binary=Path('../abcd/target/release/snufspin-shot'),
                    checkpoint=Path.home()/'Projects/snufspin-real-physics.5AU8Lg/stage2-fresh-160x4-731-spin-calibrated',
                    gpu=gpu)
            fit(args, 'full', list(shots.values()))
            a, b = (score(ref, root, root/(arm+'.jsonl'))['aggregate'] for arm in ('weak','full-fits'))
            print(root, 'same timed shots', accurate_intervals(refs, root, 'weak') ==
                  accurate_intervals(refs, root, 'full-fits'), 'same methods', a['methods']==b['methods'],
                  'bounce matches', a['bounce']['100ms']['matched'], b['bounce']['100ms']['matched'],
                  flush=True)


if __name__ == '__main__':
    import sys
    check(*sys.argv[1:])
