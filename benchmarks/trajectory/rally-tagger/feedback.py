"""Offline tracking ablation. Never use event labels for detection selection."""
import json
import os
from pathlib import Path
import subprocess
import sys

from reproject import index, read_rows, write

cache = Path('../weak')
stage = Path.home()/'Projects/snufspin-real-physics.5AU8Lg/stage2-fresh-160x4-731-spin-calibrated'
binary = Path('../oracle/target/release/snufspin-shot')
sources = {'historical':Path('../candidates/historical.jsonl'),'test':Path('../abcd/labeled/test.jsonl')}


def prepare(folder):
    folder.mkdir()
    a,b = [],[]
    for split,path in sources.items():
        paths = index(read_rows(cache/f'{split}.jsonl'))
        for ref in read_rows(path):
            key = ref['id']
            cam = ref['camera']
            raw = json.loads((cache/f"{key}.json").read_text())
            assert raw["video_sha256"] == ref["video_sha256"]
            if split=='test':
                cam = json.loads(Path(f'../auto-paint/{key}.json').read_text())['camera']
            assert cam['position_m'][0]<0 or cam['position_m'][0]>23.77
            assert paths[key]['frame_times_s']==ref['frame_times_s']
            a.append(dict(id=key,camera=cam,frame_times_s=ref['frame_times_s'],samples=ref['samples']))
            b.append(dict(paths[key],camera=cam))
    write(folder/'A.jsonl',a)
    write(folder/'B.jsonl',b)


def physics(gpu,src,dst):
    env = dict(os.environ,ORACLE_GAP='0.40')
    env.pop('ORACLE_LOCK',None)
    subprocess.run([binary,'--gpu',gpu,'infer-real-physics',stage,src,dst],check=True,env=env)


def tag(folder,model,gpu,arm):
    base = folder/model
    base.mkdir(exist_ok=True)
    src = (folder if arm in 'AB' else base)/f'{arm}.jsonl'
    dst = base/arm
    weights = Path.home()/'Projects/snufspin-pose-tagger.ygGsi3/models/ball'
    extra = []
    if model=='v5b-real':
        weights = Path('../abcd/v5b-real')
        extra = ['--thresholds','0.55,0.55,0.4']
    subprocess.run(['../abcd/target/release/snufspin-shot','--gpu',gpu,'infer-rallies',
                    weights,src,dst,*extra],check=True)
    physics(gpu,dst/'shots.jsonl',dst/'physics.jsonl')
    print(model,arm,'complete',flush=True)


if __name__=='__main__':
    folder = Path(sys.argv[1])
    if len(sys.argv)==2:
        prepare(folder)
    else:
        for arm in 'AB':
            tag(folder,*sys.argv[2:],arm)
