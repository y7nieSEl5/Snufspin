"""Small pose/focal sensitivity check using court paint, independent of ball labels."""
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.optimize import least_squares
from snufspin.court import LANDMARKS, LINES
from reproject import read_rows, write


def adjust(video, camera):
    cap = cv2.VideoCapture(str(video))
    frames = []
    for f in np.linspace(0, cap.get(cv2.CAP_PROP_FRAME_COUNT)-1, 13).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, im = cap.read()
        if ok:
            frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    cap.release()
    image = np.median(frames, axis=0).astype('float32')
    center = np.array(camera['position_m'])
    r = np.array(camera['world_to_camera'])
    focal = np.array(camera['focal_px'])
    principal = np.array(camera['principal_px'])

    def params(x):
        return cv2.Rodrigues(x[:3])[0] @ r, focal*(1+x[3])

    def project(points, x):
        rot, f = params(x)
        ray = (points-center) @ rot.T
        return principal+f*ray[:,:2]/ray[:,2:]

    x0 = np.zeros(4)
    data = []
    for name,(a,b) in LINES.items():
        xyz = np.linspace(LANDMARKS[a], LANDMARKS[b], 102)[1:-1]
        uv = project(xyz, x0)
        dx,dy = uv[-1]-uv[0]
        n = np.array([-dy,dx])/np.hypot(dx,dy)
        step = np.arange(-20,21)
        grid = uv[:,None,:]+step[None,:,None]*n
        profiles = cv2.remap(image, grid.astype('float32'), None, cv2.INTER_LINEAR)
        for p,line in zip(grid,profiles):
            if not ((p>0).all() and (p<np.array(image.shape[::-1])-1).all()):
                continue
            strength = line-np.median(line)
            peak = np.argmax(strength)
            if strength[peak] < 25 or abs(step[peak]) > 16:
                continue
            w = np.maximum(0, strength-.35*strength[peak])*(abs(step-step[peak])<=4)
            data.append(('service' in name, name, np.average(p,axis=0,weights=w),xyz[0],xyz[-1]))
    held, names, obs, a, b = map(np.array,zip(*data))

    def error(x):
        start = project(a,x)
        d = project(b,x)-start
        n = np.column_stack((-d[:,1],d[:,0]))/np.linalg.norm(d,axis=1)[:,None]
        return ((obs-start)*n).sum(axis=1)

    bound = np.array([.015,.015,.015,.02])
    x = least_squares(lambda x:error(x)[~held], x0, bounds=(-bound,bound),
                      loss='soft_l1', f_scale=2).x
    rot, f = params(x)
    result = dict(camera,world_to_camera=rot.tolist(),focal_px=f.tolist())
    metrics = {}
    for label, mask in [('fit',~held),('held_service',held)]:
        metrics[label] = dict(points=int(mask.sum()), lines=len(set(names[mask])),
             median_px=[float(np.median(abs(error(y)[mask]))) for y in [x0,x]])
    return result, metrics


if __name__ == '__main__':
    root=Path('../oracle/test')
    camera=next(iter(read_rows(Path('../weak/test.jsonl'))))['camera']
    adjusted, metrics=adjust(Path('../abcd/test1/clip.mp4'),camera)
    print(metrics)
    (root/'paint.json').write_text(json.dumps(metrics))
    rows=list(read_rows(root/'subset.jsonl'))
    for row in rows:
        row['input']['camera']=adjusted
    write(root/'paint-inputs.jsonl',rows)
