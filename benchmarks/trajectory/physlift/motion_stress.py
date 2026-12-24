"""Paired corruption checks at known stereo-supported times on the native clock."""
import argparse
from pathlib import Path
import json

import numpy as np

from .motion_inputs import rows,write
from .motion_stereo import interpolate


def regions(root):
    clips={}
    for split in ("validation","test"):
        refs=json.loads((root/f"{split}-reference.json").read_text())
        for r in refs.values():
            t=np.array(r["time_s"][:r["incoming"]])+r["west_start_s"]
            if np.ptp(t)<.24:
                continue
            for side in "WE":
                key=r["day"]+side+"-"+str(r["window"])
                center=t[len(t)//2]
                if min(center-t[0],t[-1]-center)<.1:
                    continue
                clips.setdefault(key,[]).append((r["id"],center,t,np.array(r["xyz_m"][:len(t)])))
    return clips


def prepare(root):
    groups=regions(root)
    with Path("stress.jsonl").open("w") as out:
        for clip in rows(Path("motion.jsonl")):
            if clip["id"] not in groups:
                continue
            centers=np.array([r[1] for r in groups[clip["id"]]])-clip["origin"]
            for mode in ("gap","switch"):
                samples=[]
                for p in clip["samples"]:
                    if np.min(abs(centers-p["time_s"]))>.10:
                        samples.append(p)
                    elif mode=="switch":
                        x,y=p["pixel"]
                        width=clip["camera"]["image_size_px"][0]
                        samples.append(dict(p,pixel=[x+(200 if x<width/2 else -200),y]))
                write(out,dict(clip,id=clip["id"]+"-"+mode,samples=samples))


def score(root):
    baseline={r["id"]:r for r in rows(Path("motion-aux/frames.jsonl")) if r["id"][:2].isdigit()}
    changed={r["id"]:r for r in rows(Path("motion-stress/frames.jsonl"))}
    source={r["id"]:r for r in rows(Path("motion.jsonl")) if r["id"][:2].isdigit()}
    result=[]
    for key,items in regions(root).items():
        clip=source[key]
        obs=np.array([s["time_s"] for s in clip["samples"]])
        for name,h,t,xyz in items:
            x=h-clip["origin"]
            if np.sum(abs(obs-x)<=.1)<5:
                continue
            mask=abs(t-h)<=.1
            if np.sum(mask)<4 or np.ptp(t[mask])<.06:
                continue
            vx=np.polyfit(t[mask]-h,xyz[mask,0],1)[0]
            if abs(vx)<3:
                continue
            target=xyz[np.argmin(abs(t-h))]
            row=dict(id=name,clip=key,time=x)
            for mode in ("base","gap","switch"):
                r=baseline[key] if mode=="base" else changed[key+"-"+mode]
                tframe=np.array(r["frame_times_s"])
                state=interpolate(tframe,r["states"],[x])[0]
                nearby=abs(tframe-x)<=.10
                row[mode]=dict(x=abs(state[0]-target[0]),z=abs(state[2]-target[2]),
                               sign=bool(vx*state[3]>0),velocity=abs(vx-state[3]),
                               high_hit_score=bool(np.max(np.array(r["probabilities"])[nearby,0])>=.55))
            result.append(row)
    Path("stress-results.json").write_text(json.dumps(result,allow_nan=False))
    print(len(result))
    for mode in ("base","gap","switch"):
        print(mode,{k:float(np.mean([r[mode][k] for r in result])) for k in result[0][mode]})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["prepare","score"])
    p.add_argument("root",type=Path)
    a=p.parse_args()
    (prepare if a.action=="prepare" else score)(a.root)
