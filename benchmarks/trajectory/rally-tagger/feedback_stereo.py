"""Epipolar distance of recovered pixels vs interpolation on identical frames."""
import json
from pathlib import Path
import sys
import numpy as np

from paint_check import cameras
from reproject import read_rows, index


def compare(folder,model,other):
    b = index(read_rows(folder/'B.jsonl'))['test1']
    c = index(read_rows(folder/model/'C.jsonl'))['test1']
    t = np.array([s['time_s'] for s in b['samples']])
    xy = np.array([s['pixel'] for s in b['samples']])
    orig = set(t)
    extra = [s for s in c['samples'] if s['time_s'] not in orig]
    times,u,d = other
    cam = c['camera']
    errors = []
    for s in extra:
        x = s['time_s']
        if x < 45:
            continue
        y = x-.321
        j = times.searchsorted(y)
        if j==0 or j==len(times) or times[j]-times[j-1]>.052:
            continue
        w = (y-times[j-1])/(times[j]-times[j-1])
        ray = (1-w)*u[j-1]+w*u[j]
        normal = np.cross(ray,d-cam['position_m'])
        a,b,z = cam['world_to_camera']@normal
        coeff = np.array([a,b])/cam['focal_px']
        linear = [np.interp(x,t,col) for col in xy.T]
        pixels = np.array([linear,s['pixel']])
        errors.append(abs((pixels-cam['principal_px'])@coeff+z)/np.linalg.norm(coeff))
    e = np.array(errors)
    return dict(added=len(extra),paired=len(e),median_px=np.median(e,0).round(2).tolist(),
                within_8px=(e<=8).sum(0).tolist(),better=int((e[:,1]<e[:,0]).sum()))


if __name__=='__main__':
    other = cameras()[0][58]
    print(json.dumps({m:compare(Path(sys.argv[1]),m,other) for m in ('ball','v5b-real')},indent=2))
