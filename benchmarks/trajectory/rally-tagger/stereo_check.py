"""March 22 auxiliary-view and shared-camera reconstruction diagnostics."""
import json
from pathlib import Path
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares

from gap_views import rays
from score import read_rows, index
from weak_summary import accurate_intervals
from frame_score import reference

root = Path('../adaptive')


def intersect(a, b, offset):
    t, u, c = a
    times, v, d = b
    j = np.clip(times.searchsorted(t+offset), 1, len(times)-1)
    gap = times[j]-times[j-1]
    w = (t+offset-times[j-1])/gap
    mask = (w >= 0) & (w <= 1) & (gap < .052)
    t, u, w, j = t[mask], u[mask], w[mask,None], j[mask]
    v = v[j-1]*(1-w)+v[j]*w
    v /= np.linalg.norm(v, axis=1)[:,None]
    dot = (u*v).sum(1)
    x = (u*(d-c)).sum(1)
    y = (v*(d-c)).sum(1)
    along = (x-dot*y)/np.maximum(1-dot**2, 1e-10)
    other = dot*along-y
    p = c+u*along[:,None]
    q = d+v*other[:,None]
    r = (p+q)*.5
    valid = ((along>0) & (other>0) & (abs(dot)<.97) &
             (r[:,2]>-.25) & (r[:,2]<6) & (abs(r[:,0]-11.885)<17) & (abs(r[:,1]-5.5)<8))
    return t[valid], r[valid], np.linalg.norm(p-q,axis=1)[valid]


def sync(a,b):
    def quality(dt):
        t, _, err = intersect(a,b,dt)
        return np.histogram(t,[0,45,90,150],weights=np.exp(-.5*(err/.08)**2))[0]
    grid = np.arange(-480,481)/60
    values = np.array([quality(dt) for dt in grid])
    peaks = grid[values.argmax(0)]
    refined = []
    for i, peak in enumerate(peaks):
        local = peak+np.arange(-20,21)*.001
        refined.append(round(float(max(local,key=lambda dt:quality(dt)[i])),3))
    return refined, values.max(0).round(1).tolist()


def inputs():
    rows = {56:next(iter(read_rows(Path('../weak/test.jsonl'))))}
    for i in (57,58,59):
        rows[i] = next(iter(read_rows(root/f'view{i}/input.jsonl')))
    return {k:rays(v) for k,v in rows.items()}


def flight(points, hit, bounce):
    """Robust short-flight quadratic, free intercept and free plane crossing."""
    t, xyz, err = points
    mask = (t>=hit+.025) & (t<bounce-.025) & (err<.16)
    t, xyz = t[mask]-bounce, xyz[mask]
    if len(t)<12 or np.ptp(t)<.40:
        return
    design = np.column_stack([np.ones_like(t),t,.5*t*t])
    seed = np.linalg.lstsq(design, xyz, rcond=None)[0]
    result = least_squares(lambda x:(design@x.reshape(3,3)-xyz).ravel(),
                           seed.ravel(), loss='soft_l1', f_scale=.045)
    coef = result.x.reshape(3,3)
    residual = np.linalg.norm(design@coef-xyz, axis=1)
    good = t[residual<.16]
    if (len(good)<12 or len(good)<.7*len(t) or np.ptp(good)<.4 or
            max(good)<-.18 or min(good)>hit-bounce+.22):
        return
    p,v,a = coef
    roots = [r.real for r in np.roots([a[2]*.5,v[2],p[2]-.033])
             if np.isreal(r) and abs(r)<.12 and v[2]+a[2]*r.real < -1]
    if len(roots)!=1:
        return
    dt = roots[0]
    # Project non-gravitational acceleration onto the upward normal to velocity.
    # This removes tangential drag without assuming a drag coefficient.
    mid = v+a*(min(good)+max(good))/2
    speed = np.linalg.norm(mid)
    if not 5 < speed < 60:
        return
    axis = mid/speed
    normal = np.array([0.,0.,1.])-axis[2]*axis
    lift = -(a+[0,0,9.80665])@normal/np.linalg.norm(normal)
    # Approximate Magnus threshold corresponding to 300 rpm with zero sidespin.
    s = .033*10*np.pi/speed
    threshold = .03676*speed**2*s/(1+2.2*s)
    spin = 'flat' if abs(lift)<=threshold else ('topspin' if lift>0 else 'slice')
    return dict(landing=(p+dt*v+.5*dt**2*a)[:2], velocity=v, acceleration=a,
                spin=spin, crossing=bounce+dt, start=bounce+min(good))


def compare(refs, model, tracks, base=root/'test', details=None):
    folder = base/model
    hits = index(read_rows(folder/'events.jsonl'))['test1']['hits']
    truth = reference(refs['test1'],'hit')
    results = {}
    for arm in ('strict','adaptive','global'):
        _, _, timed = accurate_intervals(refs,folder,arm)
        fits = index(read_rows(folder/f'{arm}.jsonl'))
        if arm=='strict':
            baseline = timed
        scores = []
        for k,i in sorted(timed):
            if truth[i]<45: continue
            h = min(hits,key=lambda x:abs(x['time_s']-truth[i]))
            fit = fits[h['id']]
            bounce = next(t for t in reference(refs[k],'bounce') if truth[i]<t<truth[i+1])
            assert abs(h['time_s']+fit['refined_bounce_s']-bounce)<=.10
            estimates = [flight(points,truth[i],bounce) for points in tracks]
            if not all(estimates):
                continue
            start,end = np.array(fit['incoming_span_s'])+h['time_s']
            if start<truth[i]-.06 or start<max(e['start'] for e in estimates)-.22:
                continue
            def speed(e):
                t = np.linspace(start,end,33)-bounce
                vel = e['velocity']+t[:,None]*e['acceleration']
                return np.average(np.linalg.norm(vel,axis=1),weights=[.5]+[1]*31+[.5])*3.6
            speeds = list(map(speed,estimates))
            land = estimates[0]['landing']
            delta = max(np.linalg.norm(e['landing']-land) for e in estimates)
            spins = {e['spin'] for e in estimates}
            scores.append(dict(i=i,new=(k,i) not in baseline,
                distance=np.linalg.norm(land-fit['landing_m'][:2]),
                speed=abs(speeds[0]-fit['speed_kmh']),
                timing=abs(estimates[0]['crossing']-bounce)*1000,
                drift=delta, speed_range=np.ptp(speeds),
                proxy=spins.pop() if len(spins)==1 else None, call=fit['spin']['class'],
                gap=np.ptp(fit['detected_bounce']['bracket_s'])*1000))
        if details is not None:
            details[arm] = {s['i']:s for s in scores}
        results[arm] = dict(timed=len(timed), checked=summary(scores),
                            gained=summary([s for s in scores if s['new']]),
                            long=summary([s for s in scores if s['gap']>70.01]))
    return results


def summary(rows):
    if not rows:
        return {'n':0}
    both = [s for s in rows if s['proxy'] and s['call']]
    return dict(n=len(rows), medians={k:round(float(np.median([s[k] for s in rows])),3)
                for k in ('distance','speed','timing','drift','speed_range','gap')},
                within_1m=sum(bool(s['distance']<=1) for s in rows),
                within_5kmh=sum(bool(s['speed']<=5) for s in rows),
                stable=sum(bool(s['proxy']) for s in rows),
                reported=sum(bool(s['call']) for s in rows),
                comparable=len(both),agree=sum(s['proxy']==s['call'] for s in both))


def calibrate(rows, marks, bound):
    from scipy.spatial.transform import Rotation
    t,u,c = rows[56]
    times,v,d = rows[58]
    mask = (t<45) & (t>0)
    t,u = t[mask],u[mask]
    marks = np.array([m for m in marks if m<45])

    def residual(x):
        j = np.clip(times.searchsorted(t+x[0]),1,len(times)-1)
        w = np.clip((t+x[0]-times[j-1])/(times[j]-times[j-1]),0,1)
        r = Rotation.from_rotvec(x[1:4]).apply(v[j-1]*(1-w[:,None])+v[j]*w[:,None])
        s = Rotation.from_rotvec(x[4:]).apply(u)
        n = np.cross(s,r)
        miss = (n@(d-c))/np.maximum(np.linalg.norm(n,axis=1),.1)
        dot = (s*r).sum(1)
        along = (s@(d-c)-dot*(r@(d-c)))/np.maximum(1-dot**2,1e-6)
        height = c[2]+along*s[:,2]
        # Estimate the height at each labeled bounce from the incoming flight.
        ground = []
        for m in marks:
            local = (t<m-.025)&(t>m-.35)
            if local.sum()>=8 and max(t[local])>m-.16:
                ground.append(np.polyfit(t[local]-m,height[local],2)[-1]-.033)
        return np.r_[miss,np.repeat(ground,5),x[1:]*3]

    x = [-.35]+[0]*6
    for scale in [.2,.05]:
        x = least_squares(residual,x,loss='cauchy',f_scale=scale,
                          bounds=([-.45]+[-bound]*6,[-.25]+[bound]*6)).x
    for k,rot in [(56,x[4:]),(58,x[1:4])]:
        t,u,c = rows[k]
        rows[k] = t,Rotation.from_rotvec(rot).apply(u),c
    return x


def partial(track, h, fit, hit, bounce):
    t,p,e = track
    samples = fit['samples']
    s = np.array([r['time_s']+h['time_s'] for r in samples])
    xyz = np.array([r['position_m'] for r in samples])
    j = np.clip(s.searchsorted(t),1,len(s)-1)
    ok = ((t>=max(hit+.03,s[0])) & (t<=min(bounce-.03,s[-1],
          h['time_s']+fit['refined_bounce_s'])) & (e<.16) & (s[j]-s[j-1]<.055))
    t,p = t[ok],p[ok]
    if len(t)<10 or np.ptp(t)<.18:
        return
    pred = np.column_stack([np.interp(t,s,x) for x in xyz.T])
    design = np.column_stack([np.ones_like(t),t-t.mean()])
    def line(y):
        return np.linalg.lstsq(design,y,rcond=None)[0]
    if np.median(np.linalg.norm(design@line(p)-p,axis=1))>.10:
        return
    return float(abs(np.linalg.norm(line(p)[1])-np.linalg.norm(line(pred)[1]))*3.6)


def auxiliary(rows,refs,model,j,dt,lag,base=root/'test',details=None):
    t,p,e = intersect(rows[57],rows[j],dt)
    track = t-lag,p,e
    folder = base/model
    hits = index(read_rows(folder/'events.jsonl'))['test1']['hits']
    truth = reference(refs['test1'],'hit')
    fits = index(read_rows(folder/'global.jsonl'))
    errors = []
    full = 0
    for k,i in sorted(accurate_intervals(refs,folder,'global')[2]):
        if truth[i]<45:
            continue
        h = min(hits,key=lambda x:abs(x['time_s']-truth[i]))
        fit = fits[h['id']]
        b = next(t for t in reference(refs[k],'bounce') if truth[i]<t<truth[i+1])
        full += int(flight(track,truth[i],b) is not None)
        if np.ptp(fit['detected_bounce']['bracket_s'])>.07001:
            err = partial(track,h,fit,truth[i],b)
            if err is not None:
                errors.append(err)
                if details is not None:
                    details[i] = err
    return dict(full=full,partial_long=len(errors),
                median_kmh=round(float(np.median(errors)),2) if errors else None)


def run():
    refs = index(read_rows(Path('../abcd/labeled/test.jsonl')))
    rows = inputs()
    models = ('ball','v5b-real')
    report = {'sync':{f'{i}-{j}':sync(rows[i],rows[j]) for i,j in combinations(rows,2)}}
    report['auxiliary'] = {f'57-{j}':{lag:{m:auxiliary(rows,refs,m,j,dt,lag)
                           for m in models} for lag in (.19,.217,.264)}
                           for j,dt in [(58,-.585),(59,.037)]}
    for bound in (.02,.04,.08,.12):
        adjusted = rows.copy()
        x = calibrate(adjusted,reference(refs['test1'],'bounce'),bound)
        tracks = [intersect(adjusted[56],adjusted[58],x[0]+eps) for eps in (0,-.008,.008)]
        report[bound] = dict(parameters=x.tolist(), **{m:compare(refs,m,tracks) for m in models})
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    run()
