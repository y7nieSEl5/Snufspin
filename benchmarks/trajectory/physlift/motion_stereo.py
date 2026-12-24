"""Evaluate continuous estimates only after independent single-view inference."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .motion_inputs import rows
from .range_error import features


def nearest(clock, times):
    i = clock.searchsorted(times).clip(1,len(clock)-1)
    return i - (abs(clock[i-1]-times)<abs(clock[i]-times))


def interpolate(x, y, query):
    return np.column_stack([np.interp(query,x,col) for col in np.array(y).T])


def measure(root, arm):
    states = {r["id"]:r for r in rows(Path("motion-"+arm)/"frames.jsonl") if r["id"][:2].isdigit()}
    source = {r["id"]:r for r in rows(Path("motion.jsonl")) if r["id"][:2].isdigit()}
    result = []
    for split in ("validation","test"):
        refs = json.loads((root/f"{split}-reference.json").read_text())
        for r in refs.values():
            times = np.array(r["time_s"])+r["west_start_s"]
            xyz = np.array(r["xyz_m"])
            for side in "WE":
                key = r["day"]+side+"-"+str(r["window"])
                clip, pred = source[key], states[key]
                cam, origin = clip["camera"],clip["origin"]
                t = np.array(pred["frame_times_s"])+origin
                ix = nearest(t,times)
                assert max(abs(t[ix]-times)) < .011
                state = interpolate(t,pred["states"],times)
                detections = {s["time_s"]:s["pixel"] for s in clip["samples"]}
                measured = np.array([detections.get(clip["frame_times_s"][i],[np.nan]*2) for i in ix])
                world = interpolate(times,xyz,t[ix])
                q = (world-cam["position_m"]) @ np.array(cam["world_to_camera"]).T
                errors = np.linalg.norm(q[:,:2]/q[:,2,None]*cam["focal_px"]+cam["principal_px"]-measured,axis=1)
                ray = xyz-cam["position_m"]
                ray /= np.linalg.norm(ray,axis=1)[:,None]
                delta = state[:,:3]-xyz
                # Within each uninterrupted reference arc compare signed travel
                # with a local fitted slope, excluding the impact neighborhood.
                for j,u in enumerate(times):
                    mask = (abs(times-u)<=.10) & ((np.arange(len(times))<r["incoming"])==(j<r["incoming"]))
                    vx = None
                    if mask.sum()>=4 and np.ptp(times[mask])>=.06:
                        vx = float(np.polyfit(times[mask]-u,xyz[mask,0],1)[0])
                    result.append(dict(id=r["id"]+"-"+side,split=split,t=u,
                        gap=bool(np.isnan(errors[j])), far=bool(errors[j]>35),
                        error=np.linalg.norm(delta[j]),height=abs(delta[j,2]),x=abs(delta[j,0]),
                        depth=abs(ray[j]@delta[j]),vx=vx,est=state[j,3],
                        below=bool(state[j,2]<0)))
    return result


def summarize(samples):
    v = [s for s in samples if s["vx"] is not None and abs(s["vx"])>=3]
    if not samples:
        return {}
    stats = {k:float(np.mean([r[k] for r in samples])) for k in ("x","height","depth","below")}
    stats.update(n=len(samples),direction_n=len(v),
                 sign=float(np.mean([r["est"]*r["vx"]>0 for r in v])) if v else None,
                 velocity_mae=float(np.mean([abs(r["est"]-r["vx"]) for r in v])) if v else None)
    return stats


def depth_quality(root):
    model = json.loads(Path("range-model.json").read_text())
    report = {}
    for split in ("validation","test"):
        refs = json.loads((root/f"{split}-reference.json").read_text())
        inputs = {r["id"]:r["input"] for r in rows(root/f"{split}-inputs.jsonl")}
        samples = []
        for pred in rows(Path(f"{split}-depth.jsonl")):
            name = pred["id"]
            ref = refs[name[:-2]]
            view = inputs[name]
            cam = view["camera"]
            obs = view["detections"]
            t = np.array([s["time_s"] for s in obs])
            xyz = interpolate(ref["time_s"],ref["xyz_m"],t)
            truth = np.linalg.norm(xyz-cam["position_m"],axis=1)
            x = features(obs,pred,cam)
            sigma = np.exp(((x-model["mu"])/model["scale"]).clip(-4,4)@model["beta"]+model["bias"]).clip(.15,5)
            err = abs(truth-pred["neural_depth_m"])
            mask = (abs(np.array(ref["time_s"])[nearest(np.array(ref["time_s"]),t)]-t)<.009)
            for i in np.flatnonzero(mask & (np.array(pred["confidence"])>=.45)):
                samples.append((err[i],sigma[i],pred["confidence"][i]))
        err,sig,clean = np.array(samples).T
        report[split]=dict(n=len(samples),mae=err.mean(),error_rank=spearmanr(err,sig).statistic,
                           unclean_rank=spearmanr(err,1-clean).statistic,
                           quartile_mae=[err[q].mean() for q in np.array_split(np.argsort(sig),4)])
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("arm")
    args=parser.parse_args()
    data=measure(args.root,args.arm)
    report={}
    for split in ("validation","test","all"):
        sel=[r for r in data if split=="all" or r["split"]==split]
        report[split]=summarize(sel)
        for tag in ("gap","far"):
            report[split+"_"+tag]=summarize([r for r in sel if r[tag]])
    report["stage2_depth"]=depth_quality(args.root)
    print(json.dumps(report,indent=2,allow_nan=False))
    Path(args.arm+"-stereo-frames.json").write_text(json.dumps(data,allow_nan=False))
