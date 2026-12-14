"""Offline candidate ablations. Use the frozen camera and original PTS."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from reproject import distinct, read_rows, write
from track_paths import associate


def moving_candidates(times, frames, size):
    """Reject recurring clutter unless the point is supported by transiting motion."""
    scale = size[0]/1920
    cells = defaultdict(set)
    points = []
    by_frame = defaultdict(list)
    for i,raw in enumerate(frames):
        for x,y,s in distinct(raw,size):
            p = (x/scale,y/scale)
            key = tuple(int(z//16) for z in p)
            cells[key].add(int(times[i]))
            points.append((i,p,key,[x,y,s]))
            by_frame[i].append(p)
    # Count independent seconds with detections nearby, not overlapping windows.
    hot = set()
    for x,y in list(cells):
        bins = set().union(*(cells.get((x+u,y+v),set()) for u in (-1,0,1) for v in (-1,0,1)))
        if len(bins)>=max(8,.1*times[-1]):
            hot.add((x,y))
    def transits(i,p):
        # Keep straight tracks crossing an otherwise recurrent region.
        for step in (2,3,4,5):
            if i<step or i+step>=len(times) or times[i+step]-times[i-step]>.2:
                continue
            for a in by_frame[i-step]:
                for b in by_frame[i+step]:
                    extent = math.dist(a,b)
                    if 48<=extent<=500 and math.dist(p,((a[0]+b[0])/2,(a[1]+b[1])/2))<8:
                        return True
        return False
    result = [[] for _ in frames]
    for i,p,key,blob in points:
        if key not in hot or transits(i,p):
            result[i].append(blob)
    return result


def link(times, frames, size):
    """Form short tracks with constant-velocity matching, then link across dropouts."""
    scale = 1920/size[0]
    tracks, active = [], []
    def distance(a,b):
        return math.dist(a,b)*scale
    for i,frame in enumerate(frames):
        if not frame:
            continue
        active = [j for j in active if times[i]-times[tracks[j][-1][0]]<=.1]
        edges = []
        for j in active:
            track = tracks[j]
            last,p = track[-1]
            dt = times[i]-times[last]
            pred = p
            if len(track)>1:
                first,q = track[-2]
                pred = [x+(x-y)*dt/(times[last]-times[first]) for x,y in zip(p,q)]
            for h,(x,y,s) in enumerate(frame):
                err = distance(pred,(x,y))
                if distance(p,(x,y))<=12+dt*3500 and (len(track)==1 or err<=14+dt*450):
                    edges.append((err+dt*150-(8 if len(track)>1 else 0),j,h))
        used, assigned = set(), set()
        for _,j,h in sorted(edges):
            if j not in used and h not in assigned:
                tracks[j].append((i,frame[h][:2]))
                assigned.add(h)
                used.add(j)
        for h,blob in enumerate(frame):
            if h not in assigned:
                active.append(len(tracks))
                tracks.append([(i,blob[:2])])
    # Keep tracks with measurable displacement. Discount small fragments.
    tracks = sorted((v for v in tracks if len(v)>=3 and
                     max(distance(v[0][1],p) for _,p in v)>10),key=lambda v:v[-1][0])
    scores, prev, prefix = [], [], []
    for j,v in enumerate(tracks):
        i,p = v[0]
        best = (0.,-1)
        for h in reversed(range(j)):
            u = tracks[h]
            k,q = u[-1]
            dt = times[i]-times[k]
            if dt<=0:
                continue
            if dt>.6:
                best = max(best,(prefix[h][0]-2,prefix[h][1]))
                break
            # Allow impact turns. Penalize instantaneous long jumps and restarts.
            cost = min(6., max(0.,distance(p,q)-20-1800*dt)/35)
            best = max(best,(scores[h]-cost,h))
        scores.append(best[0]+len(v)-2)
        prev.append(best[1])
        prefix.append(max(prefix[-1] if j else (0.,-1),(scores[-1],j)))
    result = {}
    if scores:
        j = prefix[-1][1]
        while j>=0:
            result.update(tracks[j])
            j = prev[j]
    return result


def build(root, spacing, mode, output):
    from fresh_batch import ROOT, SOURCES, PLAN, rectify
    rows = []
    for row in read_rows(root/'reference/tracks.jsonl'):
        key = row['id']
        data = json.loads((root/key/('candidates.json' if spacing==1 else 'spacing2.json')).read_text())
        frames = data['blobs']
        times = row['frame_times_s']
        if (data['video_sha256']!=row['video_sha256'] or data.get('spacing',1)!=spacing
                or len(frames)!=len(times)):
            raise ValueError('Candidate source mismatch')
        size = row['camera']['image_size_px']
        selected = {int(k):p for k,p in data['selected'].items()}
        if mode!='baseline':
            frames = moving_candidates(times,frames,size)
        path = link(times,frames,size) if mode=='link' else associate(times,frames,selected,size)
        cal = json.loads((ROOT/SOURCES[PLAN[key][0]]['calibration']).read_text())
        if cal['camera_model']=='fisheye':
            # Use the original lens parameters before applying the frozen court fit.
            scale = [v/cal['image_shape'][k] for v,k in zip(size,('width','height'))]
            cam = dict(image_size_px=size,focal_px=[cal['K'][j][j]*s for j,s in enumerate(scale)],
                       principal_px=[(cal['K'][j][2]+.5)*s-.5 for j,s in enumerate(scale)])
            _,path,_ = rectify(np.zeros(size[::-1],np.uint8),path,cam,cal)
        samples = [dict(time_s=times[i],pixel=path[i]) for i in sorted(path)]
        if spacing==1 and mode=='baseline' and row['samples']!=samples:
            raise ValueError('Frozen track replay diverged')
        rows.append(dict(row,samples=samples))
        print(key,len(row['samples']),len(samples),flush=True)
    write(output,rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('spacing',type=int,choices=[1,2])
    parser.add_argument('mode',choices=['baseline','filter','link'])
    parser.add_argument('output',type=Path)
    build(**vars(parser.parse_args()))
