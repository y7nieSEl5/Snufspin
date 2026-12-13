"""Ball-only evidence at timestamp proposals, without access to event labels."""
import json
from pathlib import Path
import sys
import numpy as np

from contact_physics import proposals
from reproject import read_rows, write


def trends(t,xy,scale):
    # Fit either side independently. Reject isolated jumps by median pairwise slope.
    sides = []
    for sign in (-1,1):
        idx = np.flatnonzero((t*sign>.012)&(t*sign<=scale))
        if len(idx)<3 or np.ptp(t[idx])<.06:
            return {}
        u,p = t[idx],xy[idx]
        a,b = np.triu_indices(len(u),1)
        use = u[b]-u[a]>=.04
        slopes = (p[b]-p[a])/(u[b]-u[a])[:,None]
        v = np.median(slopes[use],axis=0)
        x = np.median(p-u[:,None]*v,axis=0)
        err = np.median(np.linalg.norm(p-x-u[:,None]*v,axis=1))
        sides.append((v,x,err))
    (a,x,ea),(b,y,eb) = sides
    va,vb = np.linalg.norm(a),np.linalg.norm(b)
    cosine = (a@b)/max(va*vb,1)
    # Height reversal alone is also compatible with a bounce.
    reversal = -np.sign(a[0]*b[0])*min(abs(a[0]),abs(b[0]),500)/500
    return dict(turn=(1-cosine)/2,horizontal=reversal,
                kink=min(1,abs(a[0]-b[0])/700),speed=min(1,min(va,vb)/400),
                join=np.exp(-np.linalg.norm(x-y)/45),smooth=np.exp(-(ea+eb)/20))


def features(row,candidates,direct,evidence):
    samples = row['samples']
    times = np.array([s['time_s'] for s in samples])
    camera = row['camera']
    xy = np.array([s['pixel'] for s in samples]).reshape(-1,2)
    uv = (xy-camera['principal_px'])/camera['focal_px']
    directions = np.column_stack([uv,np.ones(len(uv))])@camera['world_to_camera']
    az = np.unwrap(np.arctan2(directions[:,1],directions[:,0]))
    el = np.arctan2(directions[:,2],np.linalg.norm(directions[:,:2],axis=1))
    rays = np.column_stack((az,el))*1700
    clock = np.array(direct['frame_times_s'])
    probabilities = np.array(direct['probabilities'])
    for t,p,old in candidates:
        local = abs(clock-t)<=.10
        hit = float(probabilities[local,0].max())
        bounce = float(probabilities[local,1].max())
        x = dict(peak=float(p),hit=hit,v3=float(old is not None),bounce=bounce,
                 agreement=float(old is not None and p>0 and abs(old-t)<.09))
        u = times-t
        for name,sign in [('before',-1),('after',1)]:
            d = u*sign
            mask = (d>0)&(d<.42)
            q = rays[mask]
            x[name+'_support'] = min(1,len(q)/12)
            x[name+'_extent'] = min(1,np.linalg.norm(np.ptp(q,axis=0))/200) if len(q) else 0.
        for scale in (.2,.4):
            values = trends(u,rays,scale)
            for k in ('turn','horizontal','kink','speed','join','smooth'):
                x[str(scale)+'_'+k] = float(values.get(k,0))
        fit = evidence.get((row['id'],t),{})
        x['physics'] = float(np.clip(fit.get('improvement',0)/5,-1,1))
        x['continuous'] = float('continuous' in fit and fit['continuous']<3 and fit['improvement']<1)
        yield dict(id=row['id'],time_s=t,observation_s=old,features=x)


def generate(folder,out):
    evidence = {(r['id'],r['time_s']):r for r in read_rows(out/'evidence.jsonl')}
    write(out/'features.jsonl',(r for row,candidates,direct in proposals(folder)
                               for r in features(row,candidates,direct,evidence)))


if __name__=='__main__':
    generate(*map(Path,sys.argv[1:]))
