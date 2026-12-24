"""Measure incremental value over the frozen selector and characterize missed hits."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .motion_events import (TRAIN, pair, score, contrast, valid, peaks, motion_features,
                            image_features, fit, predict)
from .motion_inputs import rows


def replay_times(folder, ref):
    hits=next(rows(folder/"events.jsonl"))["hits"]
    ph={r["id"]:r for r in rows(folder/"physics.jsonl")}
    return [h["time_s"] for h in hits if valid(h["time_s"],ref)
            and not (ph[h["id"]].get("classification") or {}).get("review_only")]


def support(t, obs):
    sides=[]
    for direction in [-1,1]:
        dt=(obs-t)*direction
        subset=dt[(dt>.02)&(dt<=.16)]
        sides.append(len(subset)>=3 and np.ptp(subset)>=.06)
    return ("neither","one","both")[sum(sides)]


def candidates(row, track, calls):
    # New clips have no annotations. The evaluation caller masks unreviewed
    # intervals before passing candidates to the ranking model.
    ts = peaks(row, dict(unknown_s=[],approx_s=[]))
    return np.array(calls+[t for t in ts if all(abs(t-u)>.18 for u in calls)])


def design(row, track, times, n):
    return np.column_stack([np.arange(len(times))<n,motion_features(row,times),
                            image_features(track,times)])


def rerank(model, row, track, calls):
    times=candidates(row,track,calls)
    x=design(row,track,times,len(calls))
    scores=predict(model,x[:,model["columns"]])
    ix=np.argsort(-scores,kind="stable")[:len(calls)]
    return sorted(times[ix].tolist())


def summarize(space, arm):
    refs=json.loads((space.parent/"refs.json").read_text())
    inputs={r["id"]:r for r in rows(Path("motion.jsonl")) if r["id"] in refs}
    frames={r["id"]:r for r in rows(Path("motion-"+arm)/"frames.jsonl") if r["id"] in inputs}
    assert len(frames)==29
    samples, base, ceiling, truth = {}, {}, {}, {}
    breakdown=Counter()
    records=[]
    for key,row in frames.items():
        ref=refs[key]
        calls=replay_times(space.parent/"release"/key,ref)
        others=[t for t in peaks(row,ref) if all(abs(t-u)>.18 for u in calls)]
        times=np.array(calls+others)
        x=design(row,inputs[key],times,len(calls))
        y=np.array([any(abs(t-u)<=.1 for u in ref["truth"]) for t in times])
        samples[key]=times,x,y
        if key in TRAIN:
            continue
        base[key]=calls
        truth[key]=ref["truth"]
        ceiling[key]=times
        obs=np.array([s["time_s"] for s in inputs[key]["samples"]])
        found=pair(ref["truth"],calls)
        for t in ref["truth"]:
            status="matched" if t in found else "missed"
            evidence=support(t,obs)
            breakdown[status+"_"+evidence]+=1
            has=any(abs(t-u)<=.1 for u in others)
            records.append(dict(clip=key,t=t,status=status,support=evidence,candidate=has))
    x,y=[np.concatenate([samples[k][j] for k in sorted(TRAIN)]) for j in (1,2)]
    counts,matched=score(truth,base)
    report=dict(original=counts,possible=score(truth,ceiling)[0]["matches"],
                support=breakdown,records=records)
    rankings={}
    for name,cols in (("events",np.arange(4)),("events_motion",np.arange(22)),
                      ("events_image",np.r_[0:4,22:40]),("all",np.arange(40))):
        model=fit(x[:,cols],y.astype(float))
        model["columns"]=cols.tolist()
        report.setdefault("models",{})[name]=model
        calls={}
        for k in truth:
            t,features,_=samples[k]
            probs=predict(model,features[:,cols])
            calls[k]=t[np.argsort(-probs,kind="stable")[:len(base[k])]].tolist()
        rankings[name]=calls
        counts,matches=score(truth,calls)
        report[name]=dict(counts,gained=len(matches-matched),lost=len(matched-matches),
                          comparison=contrast(truth,base,calls),calls_by_clip=calls)
    for a,b in (("events","events_motion"),("events_image","all")):
        report[b+"_contrast"]=contrast(truth,rankings[a],rankings[b])
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("space",type=Path)
    parser.add_argument("arm")
    args=parser.parse_args()
    report=summarize(args.space,args.arm)
    Path(args.arm+"-replay.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    for name,r in report.items():
        if name not in ("records","models"):
            print(name,str(r).split("'calls_by_clip'")[0])
