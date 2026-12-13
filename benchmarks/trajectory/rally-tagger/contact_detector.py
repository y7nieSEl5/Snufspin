"""Small regularized contact selector over frozen ball-only proposals."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from frame_score import reviewed, reference, reviewed_interval
from score import match_pairs, read_rows, index
from feedback import sources

BASIC = ['peak','hit','v3','agreement','bounce']
PHYSICS = ['physics','continuous']


def learn(rows,refs,variant,penalty=.5):
    fields = list(rows[0]['features'])
    if variant=='scores':
        fields = BASIC
    elif variant.startswith('context'):
        fields = BASIC+['prev','next','rally','flight','local_v3']
        if variant!='context':
            fields += ['after_extent','after_support','0.2_horizontal','0.4_kink','0.4_join']
        if variant=='context-physics':
            fields += PHYSICS
    elif variant=='motion':
        fields = [k for k in fields if k not in PHYSICS]
    elif variant!='all':
        raise ValueError(variant)
    features,labels = [],[]
    for k,r in refs.items():
        calls = [v for v in rows if v['id']==k and reviewed(r,'hit',v['time_s'])]
        positive = {j for _,j in match_pairs(reference(r,'hit'),[v['time_s'] for v in calls],.10)}
        for j,v in enumerate(calls):
            features.append([1.]+[v['features'][name] for name in fields])
            labels.append(float(j in positive))
    x,y = np.array(features),np.array(labels)
    if len(set(labels))<2:
        raise ValueError('Need both positive and negative proposals')
    def objective(w):
        z = x@w
        reg = penalty*np.r_[0.,w[1:]]
        return np.sum(np.logaddexp(0,z)-y*z)+.5*w@reg, x.T@(expit(z)-y)+reg
    opt = minimize(objective,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True)
    if not opt.success:
        raise ValueError(opt.message)
    return dict(variant=variant,fields=fields,weights=opt.x.tolist())


def predict(model,rows):
    w = model['weights']
    logits = np.array([[1.]+[r['features'][k] for k in model['fields']] for r in rows])@w
    return [dict(id=r['id'],time_s=r['time_s'],score=float(p)) for r,p in zip(rows,expit(logits))]


def decode(calls,threshold):
    accepted = []
    for c in sorted(calls,key=lambda h:(-h['score'],h['time_s'])):
        if c['score']>=threshold and all(abs(c['time_s']-x['time_s'])>=.28 for x in accepted):
            accepted.append(c)
    return sorted(accepted,key=lambda h:h['time_s'])


def evaluate(calls,refs,threshold):
    stats = dict(truth=0,calls=0,at50=0,at100=0,downtime=0,intervals=0,separated=0)
    for k,r in refs.items():
        truth = reference(r,'hit')
        hits = decode([c for c in calls if c['id']==k],threshold)
        times = [h['time_s'] for h in hits if reviewed(r,'hit',h['time_s'])]
        stats['truth'] += len(truth)
        stats['calls'] += len(times)
        stats['at50'] += len(match_pairs(truth,times,.05))
        pairs = dict(match_pairs(truth,times,.1))
        stats['at100'] += len(pairs)
        stats['downtime'] += sum(any(a<=t<b for a,b in r['downtime_s']) for t in times)
        for i,(a,b) in enumerate(zip(truth,truth[1:])):
            if reviewed_interval(r,a,b):
                stats['intervals'] += 1
                stats['separated'] += int(i in pairs and pairs.get(i+1)==pairs[i]+1)
    return stats


def train(rows,train_refs,variant):
    held = []
    for date in sorted(set(r['recording'] for r in train_refs.values())):
        fit = {k:r for k,r in train_refs.items() if r['recording']!=date}
        test = [r for r in rows if r['id'] in train_refs and r['id'] not in fit]
        held.extend(predict(learn(rows,fit,variant),test))
    # Select the operating point only on out-of-date predictions from training.
    def rank(t):
        s = evaluate(held,train_refs,t)
        return (2*s['at100']/(s['calls']+s['truth']),s['at50'],-s['downtime'],t)
    threshold = max([i/100 for i in range(15,86,5)],key=rank)
    return dict(learn(rows,train_refs,variant),threshold=threshold),evaluate(held,train_refs,threshold)


def benchmark(folder):
    refs = index(read_rows(Path('../abcd/labeled/train.jsonl')))
    val = index(read_rows(Path('../abcd/labeled/validation.jsonl')))
    tests = {k:index(read_rows(p)) for k,p in sources.items()}
    dev = list(read_rows(folder/'dev/features.jsonl'))
    test = list(read_rows(folder/'eval/features.jsonl'))
    result = {}
    from contact_context import enrich
    for variant in ['scores','motion','all','context','context-motion','context-physics']:
        if variant=='context':
            dev,test=enrich(dev),enrich(test)
        model,cv = train(dev,refs,variant)
        (folder/f'{variant}.json').write_text(json.dumps(model,indent=2)+'\n')
        threshold = model['threshold']
        pred = predict(model,test)
        result[variant] = dict(threshold=threshold,cv=cv,validation=evaluate(predict(model,dev),val,threshold),
             **{k:evaluate(pred,r,threshold) for k,r in tests.items()})
    return result


if __name__=='__main__':
    print(json.dumps(benchmark(Path(sys.argv[1])),indent=2))
