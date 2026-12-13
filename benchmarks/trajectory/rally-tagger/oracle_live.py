"""Replay all predicted shot windows with no oracle event inputs."""
import json
import os
from pathlib import Path
import subprocess
import sys

from frame_score import score, reference
from score import match_pairs
from reproject import index, read_rows, write
from weak_summary import accurate_intervals


def run(root, split, gpu):
    ref = root/('abcd/labeled/test.jsonl' if split=='test' else 'candidates/historical.jsonl')
    refs = index(read_rows(ref))
    dest = root/'oracle'/split/'predicted'
    dest.mkdir()
    stage = Path.home()/'Projects/snufspin-real-physics.5AU8Lg/stage2-fresh-160x4-731-spin-calibrated'
    binary = root/'oracle/target/release/snufspin-shot'
    report = {}
    for model in ('v5b-real','ball'):
        base = root/f'weak/eval-path-{model}-{split}'
        raw = index(read_rows(base/'shots.jsonl'))
        patched = raw.copy()
        for row in read_rows(base/'changed-inputs.jsonl'):
            key = row['id'].split(':')[1]
            patched[key] = dict(id=key, input=row['input'])
        for variant, shots in [('path', raw), ('combined', patched)]:
            out = dest/f'{model}-{variant}'
            out.mkdir()
            events = list(read_rows(base/'events.jsonl'))
            write(out/'events.jsonl', events)
            write(out/'shots.jsonl', shots.values())
            arms = {}
            for gap in ('0','0.15','0.25','0.40'):
                path = out/f'g{gap}.jsonl'
                subprocess.run([binary,'--gpu',gpu,'infer-real-physics',stage,out/'shots.jsonl',path],
                               env=dict(os.environ,ORACLE_GAP=gap),check=True)
                metrics = score(ref,out,path)['aggregate']
                eligibility, separated, timed = accurate_intervals(refs,out,'g'+gap)
                if gap=='0':
                    arm = 'control' if variant=='path' else 'weak'
                    assert timed==accurate_intervals(refs,base,arm)[2]
                    original=timed
                # Count only successful ODE bounces, separately from fallback detections.
                fits=index(read_rows(path))
                calls=0
                n50=n100=0
                for row in events:
                    times=sorted(h['time_s']+fits[h['id']]['refined_bounce_s'] for h in row['hits']
                                 if h['id'] in fits and fits[h['id']]['method']=='two_arc_ode')
                    truth=reference(refs[row['id']],'bounce')
                    calls+=len(times)
                    n50+=len(match_pairs(truth,times,.05))
                    n100+=len(match_pairs(truth,times,.10))
                arms[gap]=dict(eligible=len(eligibility), separated=len(separated), timed=len(timed),
                               gained=len(timed-original), lost=len(original-timed), ode_calls=calls,
                               ode_50=n50, ode_100=n100, all_bounce=metrics['bounce'])
                print(split,model,variant,gap,len(timed),len(original-timed),n50,n100,calls,
                      metrics['bounce']['100ms']['matched'],metrics['bounce']['100ms']['calls'],flush=True)
            report[model+'-'+variant]=arms
    (dest/'summary.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    run(Path('..'),*sys.argv[1:])
