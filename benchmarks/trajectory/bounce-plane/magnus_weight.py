"""Secondary matched comparison at the validation-selected Magnus weight."""
import csv
import json
from pathlib import Path

import numpy as np

from magnus import run, summary


def intervals(rows, arm):
    groups = {}
    for r in rows:
        groups.setdefault(r["arm"],{})[(r["shot"],r["region"])]=r
    keys = sorted(groups["drag"])
    assert all(sorted(group)==keys for group in groups.values())
    shots, idx = np.unique([k[0] for k in keys],return_inverse=True)
    by_shot = [np.flatnonzero(idx==i) for i in range(len(shots))]
    rng = np.random.default_rng(713)
    draws = [np.concatenate([by_shot[i] for i in draw]) for draw in
             rng.integers(len(shots),size=(1000,len(shots)))]
    result = {}
    for metric in ("path_m","speed_kmh"):
        v,b = (np.array([groups[a][k][metric] for k in keys]) for a in (arm,"drag"))
        changes = [np.median(v[i])-np.median(b[i]) for i in draws]
        result[metric] = np.percentile(changes,[2.5,97.5]).tolist()
    return result


def main():
    first=json.loads(Path("magnus-results.json").read_text())
    cal=first["calibration"]
    contacts=json.loads(Path("../bounce-plane/contacts.json").read_text())
    prior=json.loads(Path("../bounce-plane/results.json").read_text())["prior_sd"]["offset"]
    grid={float(w):s for w,s in first["validation"]["labeled"].items()}
    weights=[30.,100.,300.,1000.]
    rows=run("validation",[("labeled",w) for w in weights],cal,contacts,prior)
    grid.update({w:summary([r for r in rows if r["weight"]==w]) for w in weights})
    def objective(w):
        return sum(grid[w][k][0]/grid[1.][k][0] for k in ("path_m","speed_kmh"))
    w=min(grid,key=objective)
    rows=run("test",[(a,w) for a in ("drag","labeled","predicted")],cal,contacts,prior)
    report=dict(validation=grid,weight=w)
    for name,subset in (("all",rows),("high_spin",[r for r in rows if r["high"]])):
        report[name]={a:summary([r for r in subset if r["arm"]==a]) for a in ("drag","labeled","predicted")}
        report[name]["paired_95pct_vs_drag"]={a:intervals(subset,a) for a in ("labeled","predicted")}
    Path("magnus-weight.json").write_text(json.dumps(report,indent=2)+"\n")
    with open("magnus-weight-views.csv","w") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
