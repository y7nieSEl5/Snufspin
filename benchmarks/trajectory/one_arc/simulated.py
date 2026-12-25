"""Noisy single-camera trials with known contacts and uncertain timing."""
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from ..caltennis.geometry import project
from .evaluate import run
from .fit import NET, Contact, trajectory


def generate(cameras, n=48):
    rng = np.random.default_rng(731)
    for net in (False, True):
        count = 0
        while count < n:
            sign = rng.choice([-1, 1])
            camera = cameras[rng.integers(len(cameras))]
            x = NET-sign*rng.uniform(5, 12)
            state = [x, rng.uniform(3, 8), rng.uniform(.7, 2.9),
                     sign*rng.uniform(15, 37), rng.uniform(-4, 4), rng.uniform(-3, 7),
                     rng.uniform(-200, 250), rng.uniform(-80, 80)]
            path = trajectory(state, 2.)
            target = NET if net else NET+sign*rng.uniform(3, 10)
            if sign*(path(2.)[0]-target) < 0:
                continue
            end = brentq(lambda t: path(t)[0]-target, 0, 2)
            if not .22 < end < 1.25 or not .1 < path(end)[2] < (.98 if net else 2.8):
                continue
            if not net and path(brentq(lambda t: path(t)[0]-NET, 0, end))[2] < 1.1:
                continue
            t = np.arange(.035, end-.035, 1/60)
            xyz = path(t)[:3].T
            uv = project(camera, xyz)
            if (uv < 0).any() or (uv >= camera["image_size_px"]).any():
                continue
            detections = [dict(time_s=s, pixel=p.tolist()) for s, p in
                          zip(t, uv+rng.normal(0, 2, uv.shape))]
            contacts = []
            for s in [0., end]:
                dt = np.clip(rng.normal(0, .02), -.04, .04)
                if s and net:
                    contacts.append(Contact(s+dt, net=True))
                else:
                    pos = path(s)[:3]
                    player = tuple(pos[:2]+rng.normal(0, .9, 2))
                    neighbor = None
                    if not net and (s == 0) == (count % 2 == 0):
                        v = np.array([-sign*17., 1., 2.])
                        neighbor = (pos+v*dt+rng.normal(0, .2, 3), v)
                    contacts.append(Contact(s+dt, player, neighbor))
            group = "net" if net else "volley"
            yield f"{group}-{count}", dict(camera=camera, detections=detections,
                duration_s=end), contacts, t, xyz, group
            count += 1


def predict(rows, binary, model, stem, *, one_arc_seed=False):
    src, dest = Path(stem+"-inputs.jsonl"), Path(stem+"-fits.jsonl")
    with src.open("x") as out:
        for key, inputs in rows:
            print(json.dumps(dict(id=key, input=inputs)), file=out)
    subprocess.run([binary, "infer-real-physics", model, src, dest, *(["--one-arc-seed"] if one_arc_seed else [])], check=True)
    with dest.open() as stream:
        return {r["id"]: r for r in map(json.loads, stream)}


if __name__ == "__main__":
    import sys
    root, binary, model = sys.argv[1:]
    cameras = [cam for entry in json.loads((Path(root)/"audit.json").read_text()).values()
               for cam in entry["cameras"]]
    cases = list(generate(cameras))
    fits = predict([(c[0], c[1]) for c in cases], binary, model, "sim")
    from collections import Counter
    print(Counter((c[-1], fits[c[0]]["method"]) for c in cases))
    run([(k, inp, fits[k], *rest) for k, inp, *rest in cases
         if fits[k]["method"] == "one_arc_spline"], "sim.csv")
