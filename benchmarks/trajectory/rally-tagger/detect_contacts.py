"""Offline hit detection on multi-frame ball tracks. Never trims footage."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from bisect import bisect_left

from frame_score import peaks
from reproject import read_rows, write, index


def select(key,old,frames,evidence=None,threshold=.45):
    """Return accepted hits plus all proposals for auditing uncertain contacts."""
    proposals = []
    for t,p in peaks(frames,0,.10):
        nearest = min(old,key=lambda x:abs(t-x),default=None)
        delta = abs(nearest-t) if nearest is not None else float('inf')
        paired = delta<=.14
        accepted = (paired and p>=threshold) or (p>=.55 and delta<3) or p>=.75
        reason = 'candidate' if accepted else 'weak'
        if accepted and evidence is not None and p<.65:
            fit = evidence.get((key,t),{})
            if fit.get('continuous',float('inf'))<3 and fit['improvement']<1:
                reason = 'continuous'
        proposals.append(dict(time_s=(t+nearest)/2 if paired else t,score=p,
                              peak_s=t,observation_s=nearest if paired else None,reason=reason))
    selected = []
    for h in sorted(proposals,key=lambda a:(-a['score']-.1*(a['observation_s'] is not None),a['time_s'])):
        if h['reason']!='candidate':
            continue
        if any(abs(h['time_s']-x['time_s'])<.28 for x in selected):
            h['reason'] = 'duplicate'
            continue
        h['reason'] = 'selected'
        selected.append(h)
    return sorted(selected,key=lambda h:h['time_s']),proposals


def export(folder,dest,evidence=None,threshold=.45):
    v3 = index(read_rows(folder/'ball/B/events.jsonl'))
    v5 = index(read_rows(folder/'v5b-real/B/frames.jsonl'))
    events,shots,audit = [],[],[]
    for row in read_rows(folder/'B.jsonl'):
        k = row['id']
        if len(row['frame_times_s'])!=len(v5[k]['frame_times_s']) or any(
                abs(a-b)>.0001 for a,b in zip(row['frame_times_s'],v5[k]['frame_times_s'])):
            raise ValueError(f'Frame clock mismatch for {k}')
        old = [h['time_s'] for h in v3[k]['hits']]
        hits,all_peaks = select(k,old,v5[k],evidence,threshold)
        audit.append(dict(id=k,proposals=all_peaks))
        samples = row['samples']
        times = [d['time_s'] for d in samples]
        for j,h in enumerate(hits):
            start = h['time_s']
            # Limit only the auxiliary reconstruction window. No multiple-bounce veto.
            end = min(start+3,hits[j+1]['time_s']) if j+1<len(hits) else start+3
            ds = [dict(time_s=d['time_s']-start,pixel=d['pixel'])
                  for d in samples[bisect_left(times,start):bisect_left(times,end)]]
            h.update(id=f'{k}-{j}',has_shot=len(ds)>=2)
            if h['has_shot']:
                shots.append(dict(id=h['id'],input=dict(camera=row['camera'],detections=ds,
                                  duration_s=ds[-1]['time_s'],score_frames=[],pre_contact=None)))
        events.append(dict(id=k,hits=hits))
    if {e['id'] for e in events}!=v3.keys() or v3.keys()!=v5.keys():
        raise ValueError('Tagger clip IDs differ')
    dest.mkdir()
    write(dest/'events.jsonl',events)
    write(dest/'shots.jsonl',shots)
    write(dest/'proposals.jsonl',audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tracks',type=Path,help='multi-frame WASB tracks, one clip per JSON line')
    parser.add_argument('output',type=Path,help='fresh output directory')
    parser.add_argument('--binary',required=True,type=Path)
    parser.add_argument('--v3',required=True,type=Path)
    parser.add_argument('--v5',required=True,type=Path)
    parser.add_argument('--gpu',default='0')
    parser.add_argument('--physics',type=Path,help='optional frozen Stage2 directory for continuous-flight check')
    args = parser.parse_args()
    folder = args.output
    folder.mkdir(parents=True)
    shutil.copyfile(args.tracks,folder/'B.jsonl')
    for model,path,flags in [('ball',args.v3,[]),('v5b-real',args.v5,['--thresholds','0.55,0.55,0.4'])]:
        (folder/model).mkdir()
        subprocess.run([args.binary,'--gpu',args.gpu,'infer-rallies',path,folder/'B.jsonl',
                        folder/model/'B',*flags],check=True)
    evidence = None
    if args.physics:
        from contact_physics import run
        def fit(gpu,source,dest):
            subprocess.run([args.binary,'--gpu',gpu,'infer-real-physics',args.physics,source,dest],check=True)
        run(folder,folder/'physics',args.gpu,fit)
        evidence = {(d['id'],d['time_s']):d for d in read_rows(folder/'physics/evidence.jsonl')}
    export(folder,folder/'detected',evidence)


if __name__=='__main__':
    main()
