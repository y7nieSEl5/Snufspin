"""Frozen frame predictions, explicit motion readout and observation interventions."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata

from .motion_inputs import rows

TRAIN = {"p2","p3","t1","t2","t3","v5"}
PILOTS = ("mar4","mar9","oct2")


def match_pairs(truth, calls, tol=.1):
    # Monotonic maximum-cardinality pairing. Break ties by absolute error.
    a, b = sorted(truth), sorted(calls)
    d = [(0,0.,())]*(len(b)+1)
    for t in a:
        prev, d = d, [d[0]]
        for j,u in enumerate(b):
            best = max(prev[j+1],d[-1])
            if abs(t-u)<=tol:
                n,cost,items=prev[j]
                best=max(best,(n+1,cost-abs(t-u),items+((t,u),)))
            d.append(best)
    return d[-1][2]


def pair(truth, calls, tol=.1):
    return {t for t, _ in match_pairs(truth, calls, tol)}


def score(truth, calls):
    matches = {(k,t) for k,y in truth.items() for t in pair(y,calls[k])}
    tight = sum(len(pair(y,calls[k],.05)) for k,y in truth.items())
    total, count = sum(map(len,truth.values())),sum(map(len,calls.values()))
    return dict(marks=total,calls=count,matches=len(matches),tight=tight,extra=count-len(matches),
                f1=2*len(matches)/(total+count)),matches


def valid(t, ref):
    return (not any(a<=t<b for a,b in ref["unknown_s"])
            and all(abs(t-u)>.1 for u in ref["approx_s"]))


def intervention(events, inputs, space, aux):
    labels = {r["id"]:r for r in rows(aux.parent/"abcd/reviewed-final/train.jsonl")}
    pilot = {r["key"]:r for r in json.loads(next(space.glob("outputs/caltennis-review*/data/review.json")).read_text())}
    output = {}
    for keys, variants in ((PILOTS,("base","branch")), (tuple(labels),("original","extend","projected","external"))):
        for kind in ("hit","bounce"):
            base = None
            truth, ok = {}, {}
            for k in keys:
                if k in pilot:
                    truth[k]=[m["time"] for m in pilot[k]["marks"] if m["kind"]==kind]
                    ok[k]=lambda t:True
                else:
                    r = labels[k]
                    def reviewed(t,r=r):
                        return (any(a-1e-6<=t<=b+1e-6 for a,b in r["coverage_s"].get(kind,[]))
                                and not any(e["kind"]==kind and e.get("uncertain_s") is not None
                                            and abs(t-e["time_s"])<=e["uncertain_s"] for e in r["events"]))
                    ok[k]=reviewed
                    truth[k]=[m["time_s"] for m in r["events"] if m["kind"]==kind
                              and m.get("uncertain_s") is None and reviewed(m["time_s"])]
            for v in variants:
                calls = {}
                changes = 0
                for k in keys:
                    tag=k+"-"+v
                    calls[k]=[e["time_s"] for e in events[tag][kind+"s"] if ok[k](e["time_s"])]
                    before = inputs[k+"-"+variants[0]]
                    after = inputs[tag]
                    assert before["camera"]==after["camera"] and before["frame_times_s"]==after["frame_times_s"]
                    old,new = [{s["time_s"]:s["pixel"] for s in r["samples"]} for r in (before,after)]
                    changes += sum(old.get(t)!=new.get(t) for t in old.keys()|new.keys())
                counts,matches=score(truth,calls)
                if base is None:
                    base=matches
                output[kind+"-"+v]=dict(counts, gains=len(matches-base), losses=len(base-matches),
                                         edits=changes, additions=sorted(matches-base))
    return output


def auc(y,x):
    y=np.array(y,dtype=bool)
    n=y.sum()
    if n==0 or n==len(y):
        return None
    return float((rankdata(x)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))


def motion_features(row, query):
    t = np.array(row["frame_times_s"])
    states = np.array(row["states"])
    prob = np.array(row["probabilities"])
    center = np.clip(t.searchsorted(query),0,len(t)-1)
    out = [prob[center]]
    for dt in (.08,.16):
        # Average on opposite sides of the candidate, avoiding a frame at impact.
        sides=[]
        for sign in (-1,1):
            ix = t.searchsorted(query[:,None]+sign*dt*np.array([.65,1.,1.35]))
            ix = np.clip(ix,0,len(t)-1)
            sides.append(states[ix].mean(1))
        l,r = sides
        vl,vr=l[:,3:],r[:,3:]
        norm=lambda x: np.linalg.norm(x,axis=1)
        cos=(vl*vr).sum(1)/np.maximum(norm(vl)*norm(vr),.001)
        out.append(np.column_stack([norm(vl-vr),abs(vl[:,0]-vr[:,0]),-vl[:,0]*vr[:,0],
                                    -cos,vr[:,2]-vl[:,2],abs(norm(vr)-norm(vl)),
                                    states[center,2],np.minimum(norm(vl),norm(vr)),
                                    norm(l[:,:3]-r[:,:3])]))
    return np.column_stack(out)


def peaks(row, ref):
    p = np.array(row["probabilities"])[:,0]
    t = np.array(row["frame_times_s"])
    ix = np.flatnonzero((p>=.03)&(p>np.r_[-1,p[:-1]])&(p>=np.r_[p[1:],-1]))
    picked = []
    for i in sorted(ix,key=lambda i:-p[i]):
        if all(abs(t[i]-t[j])>=.18-1e-6 for j in picked):
            picked.append(i)
    return np.array([t[i] for i in sorted(picked) if valid(t[i],ref)])


def fit(x,y):
    mu,sd=x.mean(0),x.std(0).clip(.001)
    z=np.column_stack([np.ones(len(x)),((x-mu)/sd).clip(-5,5)])
    def objective(w):
        logits=z@w
        penalty=np.r_[0.,w[1:]]
        return (np.sum(np.logaddexp(0,logits)-y*logits)+.5*penalty@penalty,
                z.T@(expit(logits)-y)+penalty)
    opt=minimize(objective,np.zeros(z.shape[1]),jac=True,method="L-BFGS-B")
    assert opt.success, opt.message
    return dict(center=mu.tolist(),scale=sd.tolist(),weights=opt.x.tolist())


def predict(model,x):
    z=((x-model["center"])/model["scale"]).clip(-5,5)
    return expit(z@model["weights"][1:]+model["weights"][0])


def image_features(clip, query):
    # Use angular velocities so different camera focal lengths are comparable.
    samples=clip["samples"]
    t=np.array([s["time_s"] for s in samples])
    uv=np.array([s["pixel"] for s in samples])/clip["camera"]["focal_px"]
    feats=[]
    for u in query:
        row=[]
        for width in (.12,.24):
            v=[]
            for side in (-1,1):
                lo,hi=sorted([u+side*.02,u+side*width])
                a,b=np.searchsorted(t,[lo,hi])
                row.append(min(6,b-a)/6)
                if b-a<2:
                    v.append(np.zeros(2))
                else:
                    dt=t[a:b]-t[a:b].mean()
                    v.append(dt@uv[a:b]/np.dot(dt,dt))
            l,r=v
            nl,nr=np.linalg.norm(l),np.linalg.norm(r)
            row.extend([nl,nr,np.linalg.norm(l-r),abs(nl-nr),np.dot(l,r)/max(nl*nr,1e-6),
                        abs(l[0]-r[0]),l[1]-r[1]])
        feats.append(row)
    return np.array(feats).reshape(len(query),18)


def contrast(truth, a, b):
    # Resample recordings, keeping all nearby peaks and timings together.
    changes=[]
    for k,ref in truth.items():
        x=pair(ref,a[k])
        y=pair(ref,b[k])
        changes.append([len(y-x),len(x-y)])
    delta=np.subtract(*np.array(changes).T)
    draws=np.random.default_rng(731).choice(delta,(5000,len(delta))).sum(1)
    return dict(gained=int(sum(v[0] for v in changes)),lost=int(sum(v[1] for v in changes)),
                delta=int(delta.sum()),interval=np.percentile(draws,[2.5,97.5]).tolist(),
                wins=int(sum(delta>0)),losses=int(sum(delta<0)))


def discriminate(frames, refs, inputs, out):
    train, other=[],[]
    for k,ref in refs.items():
        if k not in frames:
            continue
        ts=peaks(frames[k],ref)
        y=[min((abs(t-u) for u in ref["truth"]),default=1.)<=.1 for t in ts]
        x=np.column_stack([motion_features(frames[k],ts),image_features(inputs[k],ts)])
        (train if k in TRAIN else other).extend((k,t,target,a) for t,target,a in zip(ts,y,x))
    keys,t,y,x=map(np.array,zip(*other))
    _,_,train_y,train_x=map(np.array,zip(*train))
    truth={k:r["truth"] for k,r in refs.items() if k in frames and k not in TRAIN}
    assert set(truth)==set(keys) and len(truth)==23
    result=dict(training_peaks=len(train),evaluation_peaks=len(y),clips=len(truth),
                marks=sum(map(len,truth.values())),positive_peaks=int(y.sum()))
    for col,name in [(0,"event"),(3,"delta_v"),(4,"delta_vx"),(5,"reversal"),(6,"turn"),
                     (8,"speed_change"),(9,"height"),(12,"delta_v_long"),(14,"reversal_long")]:
        result[name]=auc(y,x[:,col])
    scores={"frozen":x[:,0]}
    models={}
    for name,cols in [("events_only",np.arange(3)),("events_and_motion",np.arange(21)),
                      ("events_and_image",np.r_[0:3,21:39]),("all",np.arange(39))]:
        models[name]=fit(train_x[:,cols],train_y.astype(float))
        models[name]["columns"]=cols.tolist()
        scores[name]=predict(models[name],x[:,cols])
    result["models"]=models
    # Match the frozen call count per clip without using a test label.
    truth_matches=None
    for name,p in scores.items():
        calls={}
        for key in truth:
            ix=np.flatnonzero(keys==key)
            n=sum(x[ix,0]>=.55)
            calls[key]=t[ix[np.argsort(-p[ix],kind="stable")[:n]]].tolist()
        counts,matches=score(truth,calls)
        if truth_matches is None:
            truth_matches=matches
        result[name]=dict(counts,auc=auc(y,p),gains=len(matches-truth_matches),
                          losses=len(truth_matches-matches),calls_by_clip=calls)
    for a,b in [("events_only","events_and_motion"),("events_and_image","all")]:
        result[b+"_contrast"]=contrast(truth,result[a]["calls_by_clip"],result[b]["calls_by_clip"])
    possible,_=score(truth,{k:t[keys==k].tolist() for k in truth})
    result["attainable"]=possible["matches"]
    with out.open("w") as f:
        for i,key in enumerate(keys):
            print(json.dumps(dict(key=key,time_s=t[i],target=bool(y[i]),features=x[i].tolist(),
                                  scores={k:v[i] for k,v in scores.items()})),file=f)
    return result


def diagnostics(frames, space):
    report={}
    for variant in ("base","branch"):
        pools={"hit":[],"bounce":[],"flight":[],"downtime":[],"extra":[]}
        for clip in json.loads(next(space.glob("outputs/caltennis-review*/data/review.json")).read_text()):
            key=clip["key"]+"-"+variant
            row=frames[key]
            marks=[m["time"] for m in clip["marks"]]
            by_kind={kind:[m["time"] for m in clip["marks"] if m["kind"]==kind] for kind in ("hit","bounce")}
            for kind,ts in by_kind.items():
                pools[kind].extend(motion_features(row,np.array(ts)))
            for t in np.arange(.2,row["frame_times_s"][-1]-.2,.2):
                if min(abs(t-u) for u in marks)<.2:
                    continue
                rest=any(a<t<b for a,b in clip["downtime"])
                pools["downtime" if rest else "flight"].append(motion_features(row,np.array([t]))[0])
            for t in peaks(row,dict(unknown_s=[],approx_s=[])):
                if min(abs(t-u) for u in by_kind["hit"])>.1:
                    pools["extra"].append(motion_features(row,np.array([t]))[0])
        if pools["hit"] and pools["bounce"]:
            both=np.array(pools["hit"]+pools["bounce"])
            y=np.arange(len(both))<len(pools["hit"])
            report[variant+"-hit_vs_bounce"]={k:auc(y,both[:,col]) for k,col in
                                              [("delta_v",3),("delta_vx",4),("reversal",5),("height",9)]}
        for name,samples in pools.items():
            if samples:
                a=np.array(samples)
                report[variant+"-"+name]=dict(n=len(a),median=np.median(a,axis=0).tolist(),
                    reversal_rate=float(np.mean(a[:,5]>0)))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("space",type=Path)
    p.add_argument("aux",type=Path)
    p.add_argument("arm")
    a=p.parse_args()
    folder=Path("motion-"+a.arm)
    events={r["id"]:r for r in rows(folder/"events.jsonl")}
    inputs={r["id"]:r for r in rows(Path("motion.jsonl"))}
    assert inputs.keys()==events.keys()
    result=dict(interventions=intervention(events,inputs,a.space,a.aux))
    if a.arm!="control":
        frames={r["id"]:r for r in rows(folder/"frames.jsonl") if not r["id"][:2].isdigit()}
        refs=json.loads((a.space.parent/"refs.json").read_text())
        result["diagnostics"]=diagnostics(frames,a.space)
        result["classifier"]=discriminate(frames,refs,inputs,Path(a.arm+"-candidates.jsonl"))
    Path(a.arm+"-events.json").write_text(json.dumps(result,allow_nan=False,indent=2))
