"""Decompose the path edits without learning from the evaluation references."""
import json
from pathlib import Path
import subprocess
import sys

from reproject import write, score, read_rows, index
from weak_summary import accurate_intervals


def ablate(split, gpu):
    base = Path('../weak')
    ref = Path('../abcd/labeled/test.jsonl' if split == 'test' else '../candidates/historical.jsonl')
    refs = index(read_rows(ref))
    projects = Path.home()/'Projects'
    stage = projects/'snufspin-real-physics.5AU8Lg/stage2-fresh-160x4-731-spin-calibrated'
    cmd = ['../abcd/target/release/snufspin-shot', '--gpu', gpu]
    for mode in ['drop', 'drop-swap']:
        rows = []
        for row in read_rows(base/f'{split}.jsonl'):
            original = {p['time_s']:p for p in refs[row['id']]['samples']}
            row['samples'] = [original[p['time_s']] if mode=='drop' else p
                              for p in row['samples'] if p['time_s'] in original]
            rows.append(row)
        source = base/f'{mode}-{split}.jsonl'
        write(source, rows)
        for model in ['ball', 'v5b-real']:
            path = projects/'snufspin-pose-tagger.ygGsi3/models/ball'
            flags = []
            if model=='v5b-real':
                path = Path('../abcd/v5b-real')
                flags = ['--thresholds', '0.55,0.55,0.4']
            out = base/f'{mode}-{model}-{split}'
            subprocess.run(cmd+['infer-rallies', path, source, out]+flags, check=True)
            physics = out/'control.jsonl'
            subprocess.run(cmd+['infer-real-physics', stage, out/'shots.jsonl', physics], check=True)
            metrics = score(ref, out, physics)['aggregate']
            eligible, separated, accurate = accurate_intervals(refs, out, 'control')
            metrics['single_bounce'] = dict(eligible=len(eligible), separated=len(separated),
                                            accurate=len(accurate))
            print(out, metrics['shot_intervals'], metrics['single_bounce'], flush=True)
            (out/'ablation.json').write_text(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    ablate(*sys.argv[1:])
