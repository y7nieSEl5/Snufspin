"""Frozen Stage 2 range evidence in single and paired bounce-centred fits."""
import argparse
import json
from pathlib import Path
from subprocess import PIPE, Popen

import numpy as np

from .benchmark import metrics, prepare, request, stereo, view_seed
from .motion_inputs import rows
from .range_error import calibrate, features

MODES = ("midpoint", "uniform", "cleanliness", "strong", "off", "error")


def anchors(case, state, shift):
    view = case["views"][0]
    pre = view["incoming"]
    center = (pre[0]["time_s"]+pre[-1]["time_s"])/2
    # Use original detection times, not indices from resampled stereo views.
    valid = [(p["time_s"]+shift, d, w, sigma) for p,d,w,sigma in state
             if w >= .45 and d>0 and pre[0]["time_s"]-1e-6 <= p["time_s"]+shift
             <= view["outgoing"][-1]["time_s"]+1e-6]
    if not valid:
        return None
    incoming = [q for q in valid if q[0]<=pre[-1]["time_s"]+1e-6]
    if not incoming:
        return None
    case["seed"]["depth_m"] = min(incoming, key=lambda q:abs(q[0]-center))[1]
    case["depth_anchor_sigma_m"] = 4.
    # Six temporally distributed points limit the effect of correlated errors.
    chosen = [valid[i] for i in np.linspace(0,len(valid)-1,min(6,len(valid))).round().astype(int)]
    def make(weights):
        return [dict(time_s=t, depth_m=d, sigma_m=float(4/np.sqrt(w)))
                for (t,d,_,_),w in zip(chosen, weights, strict=True)]
    w = np.array([q[2] for q in chosen])
    precision = np.array([q[3]**-2 for q in chosen])
    return [[], make(np.ones(len(w))/len(w)), make(w/w.sum()), make(np.ones(len(w))),
            [dict(time_s=center, depth_m=case["seed"]["depth_m"], sigma_m=1e10)], make(precision/precision.sum())]


def trial(proc, root, model):
    states, singles, pairs = {}, [], []
    for split in ("validation","test"):
        refs = json.loads((root/f"{split}-reference.json").read_text())
        inputs = {r["id"]:r["input"] for r in rows(root/f"{split}-inputs.jsonl")}
        for pred in rows(Path(f"{split}-depth.jsonl")):
            name = pred["id"]
            obs = inputs[name]["detections"]
            sigma = model(features(obs, pred, inputs[name]["camera"]))
            states[name] = list(zip(obs, pred["neural_depth_m"], pred["confidence"], sigma, strict=True))
        for c in json.loads((root/f"{split}-joint.json").read_text()):
            ref = refs[c["id"]]
            ts, xyz = ref["time_s"], np.array(ref["xyz_m"])
            for side, v in zip("WE",c["views"],strict=True):
                key = c["id"]+"-"+side
                row = dict(key=key,split=split)
                singles.append(row)
                pre, post = v["incoming"],v["outgoing"]
                mid = (pre[-1]["time_s"]+post[0]["time_s"])/2
                case = dict(id=key,views=[v],seed=view_seed(v["camera"],pre,post,mid))
                sets = anchors(case,states[key],0)
                if sets is None:
                    continue
                fit = request(proc,case=case,times=ts,anchor_sets=sets)
                if "error" in fit:
                    row["error"] = fit["error"]
                    continue
                data = (None,ref["bounce_s"],ts,xyz,[ref["bounce_s"],*ref["contact_m"][:2],0])
                for mode, f in zip(MODES,fit["fits"],strict=True):
                    if f:
                        row[mode]=metrics(f,data,v["camera"])
    for key, cam, hit, data in stereo(root):
        shots = prepare(cam,data,"T")
        split, a,b,j = key.split("/")
        row = dict(key=key,split=split)
        pairs.append(row)
        if not shots:
            continue
        sets = [anchors(s,states[n+"-"+"WE"[int(j)]],d[4][3])
                for s,n,d in zip(shots,(a,b),data)]
        if None in sets:
            continue
        for mode, priors in zip(MODES,zip(*sets),strict=True):
            fit = request(proc,shots=shots,times=[d[2] for d in data],hit_s=hit,
                          radius_s=.16,rescue=False,anchors=priors)["joint"]
            if "error" not in fit:
                row[mode]=[metrics(f,d,cam) for f,d in zip(fit["shots"],data)]
    return singles,pairs


def summarize(name, records, side=None):
    common = [r for r in records if all(m in r for m in MODES)]
    print(name,"total",len(records),"common",len(common))
    if not common:
        return
    def scores(mode):
        return np.array([[s[k] for k in ("rmse_m","depth_m","landing_m","speed_kmh")]
                         for r in common for s in [r[mode] if side is None else r[mode][side]]])
    for m in MODES:
        delta = scores(m)[:,0]-scores("midpoint")[:,0]
        print(m,sum(m in r for r in records),np.median(scores(m),axis=0).round(4),
              "median paired change",round(np.median(delta),5),"worse10",sum(delta>.1))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stereo",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("--binary",default="rust/shot-model/target/release/snufspin-shot")
    args=p.parse_args()
    with Popen([args.binary,"rally"],text=True,stdin=PIPE,stdout=PIPE) as proc:
        singles,pairs=trial(proc,args.stereo,calibrate(args.reference))
        proc.stdin.close()
    Path("depth-trial.json").write_text(json.dumps(dict(singles=singles,pairs=pairs),allow_nan=False))
    for split in ("validation","test"):
        summarize(split,[r for r in singles if r["split"]==split])
    for i in range(2):
        summarize(f"pair-{i}",pairs,i)
