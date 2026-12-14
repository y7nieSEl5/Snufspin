"""Run Combined and write non-destructive keep/remove proposals on prepared tracks."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from frame_data import sha256
from reproject import read_rows, write
from retention import predict


def run(root,split,output,binary,v3,v5,gpu,analytics=None):
    files = sorted((root/split).glob('*.json'))
    prefix, count = {'validation':('v',5),'test':('t',3),'tripod':('p',3)}[split]
    expected = [f'{prefix}{i}' for i in range(1,count+1)]
    if [p.stem for p in files]!=expected:
        raise ValueError('Unexpected split inventory')
    rows = []
    for file in files:
        info = json.loads(file.read_text())
        row, = read_rows(root/file.stem/'input.jsonl')
        if (row['id']!=file.stem or row['frame_times_s']!=info['times']
                or row['video_sha256']!=info['video_sha256']):
            raise ValueError(f'Clock or source mismatch for {file.stem}')
        rows.append(row)
    output.mkdir()
    tracks = output/'tracks.jsonl'
    write(tracks,rows)
    # Explicitly leave detection physics off. Stage2 sees finalized shot windows only.
    subprocess.run([sys.executable,Path(__file__).with_name('detect_contacts.py'),tracks,output/'combined',
                    '--binary',binary,'--v3',v3,'--v5',v5,'--gpu',str(gpu)],check=True)
    directory = output/'combined/detected'
    predict(tracks,directory,output/'proposed.jsonl')
    if analytics and (directory/'shots.jsonl').stat().st_size:
        subprocess.run([binary,'--gpu',str(gpu),'infer-real-physics',analytics,directory/'shots.jsonl',
                        output/'analytics.jsonl','--adaptive-bounce-gaps'],check=True)
    assets = [binary,tracks,output/'proposed.jsonl',directory/'events.jsonl',
              *sorted(v3.glob('*.bpk')),*sorted(v5.glob('*.bpk'))]
    if analytics:
        assets.append(analytics/'weights.bpk')
    hashes = {str(p):sha256(p) for p in assets}
    (output/'hashes.json').write_text(json.dumps(hashes,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('split',choices=['validation','test','tripod'])
    parser.add_argument('output',type=Path)
    for key in ('binary','v3','v5','analytics'):
        parser.add_argument('--'+key,type=Path,required=key!='analytics')
    parser.add_argument('--gpu',default=0,type=int)
    run(**vars(parser.parse_args()))
