"""Search for projected court lines without per-camera pixel seeds."""
from pathlib import Path
import json

import cv2
import numpy as np
from scipy.optimize import differential_evolution, least_squares
from snufspin.court import LANDMARKS, LINES
from paint_check import paint, read_rows, root

out = Path('../auto-paint')


def refine(image, camera):
    height,width = image.shape
    focal = np.array(camera['focal_px'])
    center = np.array(camera['principal_px'])
    rot = np.array(camera['world_to_camera'])
    origin = np.array(camera['position_m'])
    def project(points,x):
        p = (points-origin-x[3:6]) @ rot.T @ cv2.Rodrigues(x[:3])[0].T
        return center + focal*np.exp(x[6])*p[...,:2]/p[...,2:]
    zero = np.zeros(7)
    segments = {}
    for key,(a,b) in LINES.items():
        xyz = np.linspace(LANDMARKS[a],LANDMARKS[b],400)
        p = project(xyz,zero)
        ok = (((xyz-origin)@rot[2]>1)&(p>25).all(1)&(p<[width-25,height-25]).all(1))
        if ok.any() and np.linalg.norm(np.diff(p[ok][[0,-1]],axis=0))>160:
            segments[key] = xyz[ok][[0,-1]]
    train = [k for k in segments if 'service' not in k]
    held = [k for k in segments if 'service' in k]
    if len(train)<3 or not held:
        return camera,dict(status='coverage')
    # White ridges on a darker court. Score projected samples equally per line.
    bright = cv2.morphologyEx(image,cv2.MORPH_TOPHAT,np.ones((15,15),np.uint8))
    ridge = ((bright>28)&(image>110)).astype('uint8')
    dist = cv2.distanceTransform(1-ridge,cv2.DIST_L2,5)
    pts = np.array([np.linspace(*seg,80) for seg in segments.values()])
    fit_ids = [list(segments).index(k) for k in train]
    def score(x):
        p = project(pts,x).astype('float32')
        d = cv2.remap(dist,p,None,cv2.INTER_LINEAR,borderValue=100)
        return np.mean(np.exp(-.5*(np.minimum(d,100)/3)**2),axis=1)
    def loss(y):
        return -score(np.r_[y,0.,0.,0.,0.])[fit_ids].mean()+.02*np.linalg.norm(y/.04)
    y = differential_evolution(loss,[(-.055,.055)]*3,seed=31,popsize=12,maxiter=45,
                               polish=False,tol=.001).x
    x = np.r_[y,0.,0.,0.,0.]
    for radius in (4,2,1):
        obs = {}
        for k in train:
            seg = project(segments[k],x)
            xy = paint(image,seg.ravel())
            if len(xy)>=30:
                obs[k] = xy
        if len(obs)<3 or not any('baseline' in k for k in obs):
            return camera,dict(status='weak')
        def residual(z):
            errors = []
            for k,xy in obs.items():
                a,b = project(segments[k],z)
                dx,dy = b-a
                errors.extend((xy-a)@np.array([-dy,dx])/np.hypot(dx,dy))
            return np.r_[errors,10*z/[.02,.02,.02,.25,.25,.10,.04]]
        bound = np.array([.1,.1,.1,1,1,.5,.15])
        x = least_squares(residual,x,bounds=(-bound,bound),loss='soft_l1',f_scale=radius).x
    scores = np.array([score(z) for z in (zero,x)])
    test = scores[:,[list(segments).index(k) for k in held]].mean(1)
    fit = scores[:,fit_ids].mean(1)
    accept = fit[1]>.60 and test[1]>.55 and test[1]>test[0]+.03 and fit[1]>fit[0]
    cam = dict(camera,world_to_camera=(cv2.Rodrigues(x[:3])[0]@rot).tolist(),
               position_m=(origin+x[3:6]).tolist(),focal_px=(focal*np.exp(x[6])).tolist())
    return (cam if accept else camera),dict(status='accepted' if accept else 'fallback',
            fit=fit.astype(float).round(3).tolist(),service=test.astype(float).round(3).tolist(),delta=x.round(5).tolist())


def prepare():
    out.mkdir(exist_ok=True)
    from paint_check import median_frame
    median_frame(56)
    files = [root/'fresh/ref.jsonl'] + [
        Path('../abcd/labeled')/f'{split}.jsonl' for split in ('train','validation','test')]
    for file in files:
        for row in read_rows(file):
            k = row['id']
            if k == 'test1':
                continue
            folder = root if k.startswith('view') else Path('../abcd')
            cap = cv2.VideoCapture(str(folder/k/'clip.mp4'))
            frames = []
            for f in np.linspace(0,cap.get(cv2.CAP_PROP_FRAME_COUNT)-2,11):
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(f))
                ok,im = cap.read()
                if ok:
                    frames.append(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
            cap.release()
            if not frames:
                raise ValueError(f'No frames for {k}')
            cv2.imwrite(str(out/f'{k}.png'),np.median(frames,axis=0).astype('uint8'))

    for file in [Path('../weak/test.jsonl'),root/'fresh/ref.jsonl',
                 Path('../abcd/labeled/train.jsonl'),Path('../abcd/labeled/validation.jsonl')]:
        for row in read_rows(file):
            k=row['id']
            path = Path('../paint/56.png') if k=='test1' else out/f'{k}.png'
            cam,metrics = refine(cv2.imread(str(path),0),row['camera'])
            print(k,metrics,flush=True)
            (out/f'{k}.json').write_text(json.dumps(dict(camera=cam,metrics=metrics)))


def replay(gpu):
    import subprocess
    import shutil
    import os
    from reproject import write
    stage = Path.home()/'Projects/snufspin-real-physics.5AU8Lg/stage2-fresh-160x4-731-spin-calibrated'
    for group in ('test','review'):
        for model in ('ball','v5b-real'):
            src = root/group/model
            folder = out/group/model
            folder.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src/'events.jsonl',folder/'events.jsonl')
            shots = list(read_rows(src/'shots.jsonl'))
            for shot in shots:
                k = shot['id'].rsplit('-',1)[0]
                data = json.loads((out/f'{k}.json').read_text())
                if data['metrics']['status']=='accepted':
                    shot['input']['camera'] = data['camera']
            write(folder/'shots.jsonl',shots)
            for arm in ('global','adaptive','strict'):
                binary = Path('../oracle' if arm=='global' else root)/'target/release/snufspin-shot'
                env = os.environ.copy()
                env.pop('ORACLE_LOCK',None)
                env.pop('ORACLE_GAP',None)
                if arm=='global':
                    env['ORACLE_GAP']='0.40'
                args = ['--adaptive-bounce-gaps'] if arm=='adaptive' else []
                subprocess.run([binary,'--gpu',str(gpu),'infer-real-physics',stage,
                                folder/'shots.jsonl',folder/f'{arm}.jsonl',*args],env=env,check=True)


if __name__=='__main__':
    import sys
    prepare()
    if len(sys.argv)>1:
        replay(int(sys.argv[1]))
