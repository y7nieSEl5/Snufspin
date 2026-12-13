"""March 22 court calibration from fixed image segments, independent of ball tracks."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from snufspin.court import LANDMARKS, LINES
from stereo_check import root, read_rows, rays, sync

dest = Path('../paint')
# Approximate line segment seeds identified from OpenCV LSD on temporal medians.
# Order: near baseline, doubles low/high, singles low/high, service A, center.
seeds = {
    56: [(182,632,1328,849),(1328,849,1720,722),(203,631,1060,576),
         (1075,797,1486,704),(280,644,774,609),(796,609,1485,687),(1100,640,1420,605)],
    57: [(76,543,920,535),(200,680,706,871),None,
         (490,671,1239,902),(1450,639,1750,684),(474,666,1199,613),(975,629,1257,687)],
    58: [(557,843,1521,716),(1300,621,1600,677),(5,637,556,843),
         None,(5,566,804,800),(288,645,904,622),(425,556,744,623)],
    59: [(800,570,1650,661),None,(883,930,1679,665),
         (400,596,700,569),(912,780,1508,648),(435,603,1203,714),None],
}
names = ['baseline_a','doubles_low','doubles_high','singles_low','singles_high',
         'service_a','center_service']


def median_frame(i):
    path = dest/f'{i}.png'
    if not path.exists():
        cap = cv2.VideoCapture(str(Path('../abcd/test1/clip.mp4') if i==56 else root/f'view{i}/clip.mp4'))
        images = []
        for f in range(100,8800,650):
            cap.set(cv2.CAP_PROP_POS_FRAMES,f)
            ok,im = cap.read()
            if ok:
                images.append(im)
        cap.release()
        cv2.imwrite(str(path),np.median(images,axis=0).astype('uint8'))
    return cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)


def paint(image, seed):
    a,b = np.reshape(seed,(2,2))
    dx,dy = b-a
    n = np.array([-dy,dx])/np.hypot(dx,dy)
    step = np.arange(-12,13)
    grid = np.linspace(a,b,104)[2:-2,None]+step[None,:,None]*n
    gray = cv2.remap(image,grid.astype('float32'),None,cv2.INTER_LINEAR).astype(float)
    bright = gray-np.median(gray,axis=1)[:,None]
    peak = bright.argmax(1)
    strength = bright.max(1)
    mask = (strength>22)&(abs(step[peak])<=7)
    weights = np.maximum(0,bright-.25*strength[:,None])*(abs(step-step[peak,None])<=5)
    return (grid[mask]*weights[mask,:,None]).sum(1)/weights[mask].sum(1)[:,None]


def fit(i, camera, prior=10):
    image = median_frame(i)
    data = {k:paint(image,s) for k,s in zip(names,seeds[i]) if s}
    data = {k:v for k,v in data.items() if len(v)>=15}
    xyz = np.array([[LANDMARKS[a],LANDMARKS[b]] for a,b in map(LINES.get,data)])
    def params(x):
        return (cv2.Rodrigues(x[:3])[0]@camera['world_to_camera'],
                np.array(camera['position_m'])+x[3:6],np.array(camera['focal_px'])*np.exp(x[6]))
    def errors(x):
        rot,pos,f = params(x)
        p = (xyz-pos)@rot.T
        uv = p[:,:,:2]/p[:,:,2:]*f+camera['principal_px']
        d = uv[:,1]-uv[:,0]
        normal = np.column_stack([-d[:,1],d[:,0]])/np.linalg.norm(d,axis=1)[:,None]
        return {k:(data[k]-a)@n for k,a,n in zip(data,uv[:,0],normal)}
    def objective(x):
        return np.r_[np.concatenate([e for k,e in errors(x).items() if 'service' not in k or (i==57 and k=='service_a')]),
                     prior*x/[.02,.02,.02,.25,.25,.10,.04]]
    zero = np.zeros(7)
    bound = np.array([.1,.1,.1,1,1,.5,.15])
    x = least_squares(objective,zero,bounds=(-bound,bound),loss='soft_l1',f_scale=2).x
    rot,pos,f = params(x)
    updated = dict(camera,world_to_camera=rot.tolist(),position_m=pos.tolist(),focal_px=f.tolist())
    metrics = {k:[len(data[k])]+[round(float(np.median(abs(errors(y)[k]))),2)
               for y in (zero,x)] for k in data}
    return updated,dict(delta=x.round(5).tolist(),lines=metrics)


def cameras(prior=10):
    tracks,metrics,adjusted = {},{},{}
    for i in seeds:
        path = Path('../weak/test.jsonl') if i==56 else root/f'view{i}/input.jsonl'
        row = next(iter(read_rows(path)))
        adjusted[i],metrics[i] = fit(i,row['camera'],prior)
        tracks[i] = rays(dict(row,camera=adjusted[i]))
    return tracks,metrics,adjusted


def replay(gpu):
    import os
    import shutil
    import subprocess
    from reproject import write
    stage = Path.home()/'Projects/snufspin-real-physics.5AU8Lg/stage2-fresh-160x4-731-spin-calibrated'
    _,_,cams = cameras()
    for model in ('ball','v5b-real'):
        src = root/'test'/model
        out = dest/model
        out.mkdir(exist_ok=True)
        shutil.copyfile(src/'events.jsonl',out/'events.jsonl')
        shots = list(read_rows(src/'shots.jsonl'))
        for shot in shots:
            if shot['id'].startswith('test1-'):
                shot['input']['camera'] = cams[56]
        write(out/'shots.jsonl',shots)
        for arm in ('strict','adaptive','global'):
            binary = Path('../oracle' if arm=='global' else root)/'target/release/snufspin-shot'
            env = os.environ.copy()
            env.pop('ORACLE_LOCK',None)
            env.pop('ORACLE_GAP',None)
            if arm=='global':
                env['ORACLE_GAP']='0.40'
            args = ['--adaptive-bounce-gaps'] if arm=='adaptive' else []
            subprocess.run([binary,'--gpu',str(gpu),'infer-real-physics',stage,
                            out/'shots.jsonl',out/f'{arm}.jsonl',*args],env=env,check=True)


def paired(before,after):
    ids = sorted(before.keys() & after.keys())
    if not ids:
        return dict(n=0)
    a,b = [np.array([values[i] for i in ids]) for values in (before,after)]
    return dict(n=len(ids),median=np.median([a,b],axis=1).round(3).tolist(),
                improved=int((b<a).sum()))


def evaluate(prior=10):
    from stereo_check import compare, auxiliary, index, intersect
    refs = index(read_rows(Path('../abcd/labeled/test.jsonl')))
    rows,metrics,_ = cameras(prior)
    pairs = [(56,58),(56,57),(57,58),(57,59),(56,59)]
    offsets = {f'{i}-{j}':sync(rows[i],rows[j])[0] for i,j in pairs}
    result = dict(lines=metrics,offsets=offsets)
    tracks = [intersect(rows[56],rows[58],offsets['56-58'][0]+eps) for eps in (0,-.008,.008)]
    for model in ('ball','v5b-real'):
        entry = result[model] = {}
        details = [{},{}]
        for name,base,d in zip(('original','corrected'),(root/'test',dest),details):
            entry[name] = compare(refs,model,tracks,base,d)
        for arm in ('strict','adaptive','global'):
            entry[arm] = {k:paired(*[{i:s[k] for i,s in d[arm].items() if s['gap']>70.01}
                                     for d in details]) for k in ('distance','speed')}
        for j in (58,59):
            errors = [{},{}]
            for base,d in zip((root/'test',dest),errors):
                auxiliary(rows,refs,model,j,offsets[f'57-{j}'][0],offsets['56-57'][0],base,d)
            entry[f'57-{j}'] = paired(*errors)
    return result


if __name__=='__main__':
    import sys
    if len(sys.argv)>1:
        replay(int(sys.argv[1]))
    print(json.dumps({prior:evaluate(prior) for prior in (10,3,20)},indent=2))
