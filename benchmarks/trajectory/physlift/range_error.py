"""Estimate relative range error on synthetic validation flights only."""
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from .motion_inputs import rows


def features(obs, pred, camera):
    t = np.array([q["time_s"] for q in obs])
    xy = np.array([q["pixel"] for q in obs])
    d = np.array(pred["neural_depth_m"])
    gap = np.diff(t)
    phase = expit(pred["phase_logit"])
    step = np.linalg.norm(np.diff(xy,axis=0),axis=1)
    return np.column_stack([d, np.square(d), pred["confidence"], phase, phase*(1-phase),
                            (t-t[0])/max(.01,np.ptp(t)), np.r_[0,gap], np.r_[gap,0],
                            np.r_[0,step], np.r_[0,np.abs(np.diff(d))], xy[:,1],
                            np.full(len(t),camera["focal_px"][0]), np.full(len(t),np.ptp(t))])


def calibrate(reference):
    xx, yy = [], []
    for r, entry, pred in zip(rows(reference), rows(Path("cal-input.jsonl")), rows(Path("cal-depth.jsonl"))):
        assert r["id"]==entry["id"]==pred["id"]
        view = entry["input"]
        cam = view["camera"]
        points = []
        for part, key in (("incoming","detections"), ("outgoing","outgoing_detections")):
            for p,good in zip(view.get(key,[]),r[part+"_clean"],strict=True):
                points.append((p,good,part))
        points.sort(key=lambda q:q[0]["time_s"])
        obs = [p for p,_,_ in points]
        x = features(obs,pred,cam)
        for i,(p,good,part) in enumerate(points):
            if not good or pred["confidence"][i]<.45:
                continue
            path = r[part]
            pos = [np.interp(p["time_s"],path["times_s"],axis)
                   for axis in zip(*path["positions_m"])]
            true = np.linalg.norm(np.subtract(pos,cam["position_m"]))
            xx.append(x[i])
            yy.append(abs(true-pred["neural_depth_m"][i]))
    x = np.array(xx)
    y = np.log(.1+np.array(yy))
    mu,scale = x.mean(0), x.std(0).clip(1e-6)
    z = (x-mu)/scale
    beta = np.linalg.solve(z.T@z + 50*np.eye(z.shape[1]),z.T@(y-y.mean()))
    Path("range-model.json").write_text(json.dumps(dict(n=len(y),mu=mu.tolist(),scale=scale.tolist(),
                                                       beta=beta.tolist(),bias=y.mean())))
    return lambda a: np.exp(((a-mu)/scale).clip(-4,4)@beta+y.mean()).clip(.15,5)
