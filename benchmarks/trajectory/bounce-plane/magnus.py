"""Matched, frozen-encoder incoming spline refinements. Run in the Magnus export directory."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import least_squares

from refinement import Curve, KNOTS, RADIUS
from score import frame_times, incoming, metrics, visible_event

G = np.array([0., 0., -9.80665])
I = np.eye(3)
BASIS = BSpline(KNOTS, np.eye(6), 3)


def angular_velocity(spin, velocity):
    forward = velocity / np.linalg.norm(velocity)
    left = np.cross([0., 0., 1.], forward)
    left /= np.linalg.norm(left)
    return spin[0]*left + spin[1]*np.cross(forward, left)


def calibrate():
    drag, lift, acceleration, magnitudes = [], [], [], []
    for line in open("../../data/shots.jsonl"):
        shot = json.loads(line)
        if shot["split"] != "train" or not shot["flight_supervision"] or shot["spin_rad_s"] is None:
            continue
        traj = shot["trajectory"]
        t, v = map(np.asarray, (traj["times_s"], traj["velocity_m_s"]))
        idx = np.linspace(4, len(t)-5, 16).round().astype(int)
        a = (v[idx+4]-v[idx-4]) / (t[idx+4]-t[idx-4])[:, None]
        omega = angular_velocity(shot["spin_rad_s"], v[0])
        speed = np.linalg.norm(v[idx], axis=1)
        drag.append(-v[idx]*speed[:, None])
        lift.append(np.cross(omega, v[idx]))
        acceleration.append(a-G)
        magnitudes.append(np.linalg.norm(omega))
    x, m, y = map(np.concatenate, (drag, lift, acceleration))
    # The two force directions are perpendicular. Use one common drag coefficient.
    drag_k = np.sum(x*y)/np.sum(x*x)
    k = np.sum(m*(y-drag_k*x))/np.sum(m*m)
    residual = y-drag_k*x
    rms = lambda a: float(np.sqrt(np.mean(a*a)))
    assert k > 0 and drag_k > 0
    return dict(drag=drag_k, magnus=k, train_shots=len(magnitudes),
                high_spin=float(np.percentile(magnitudes,75)), drag_rms=rms(residual),
                magnus_rms=rms(residual-k*m))


def inputs(row, curve, contact):
    te, st = frame_times(row["id"], contact["time"])["jitter"]
    return observation_inputs(row, curve, te, st)


def observation_inputs(row, curve, te, st):
    cam = row["camera"]
    detections = row["detections"]
    t = np.array([d["time_s"] for d in detections])
    keep = (t>=curve.start) & (t<=curve.end)
    u = (t[keep]-curve.start)/curve.span
    b = BASIS(u)
    controls = curve.spline.c
    tc = np.clip(te,curve.start,curve.end)
    ue = (tc-curve.start)/curve.span
    event = BASIS(ue) + (te-tc)*BASIS(ue,1)/curve.span
    zsd = np.hypot(RADIUS,curve.at(te)[1][2]*st)
    grid = (np.arange(12)+0.5)/12
    return dict(b=b, p0=b@controls, controls=controls, ev=event, zsd=zsd,
                px=np.array([d["pixel"] for d in detections])[keep],
                conf=np.asarray(row["confidence"])[keep],
                center=np.asarray(cam["position_m"]), rot=np.asarray(cam["world_to_camera"]),
                focal=np.asarray(cam["focal_px"]), pp=np.asarray(cam["principal_px"]),
                v0=curve.at(curve.start)[1], v=BASIS(grid,1)/curve.span,
                a=BASIS(grid,2)/curve.span**2)


def objective(d, spin, cal, weight, prior, *, soft_contact=True):
    b, v, a, rot = (d[k] for k in ("b","v","a","rot"))
    omega = angular_velocity(spin, d["v0"])*cal["magnus"]
    cross_matrix = np.cross(omega, I).T
    # Mean-square terms per observation; confidence weights sum to one.
    wp = np.sqrt(d["conf"]/d["conf"].sum()) / 3.
    wd = 1/(np.sqrt(len(b))*prior)
    wa = np.sqrt(weight/len(v))/cal["magnus_rms"]
    def blocks(x, jac):
        c = x.reshape(6,3)
        p = b@c
        q = (p-d["center"])@rot.T
        z = q[:,2:3]
        vel = v@c
        speed = np.linalg.norm(vel,axis=1)[:,None]
        if not jac:
            pixels = q[:,:2]/z*d["focal"]+d["pp"]
            acc = a@c-G+cal["drag"]*vel*speed-np.cross(omega,vel)
            height = [(d["ev"]@c[:,2]-RADIUS)/d["zsd"]] if soft_contact else []
            return np.concatenate([((pixels-d["px"])*wp[:,None]).ravel(),
                ((p-d["p0"])*wd).ravel(),height,(acc*wa).ravel()])
        proj = (rot[:2]-q[:,:2,None]/z[:,:,None]*rot[2])*d["focal"][None,:,None]/z[:,:,None]
        force = cal["drag"]*(speed[:,:,None]*I+vel[:,:,None]*vel[:,None,:]/speed[:,:,None])-cross_matrix
        def design(basis, mat):
            return np.einsum("nk,nij->nikj",basis,mat).reshape(-1,18)
        height = np.outer(d["ev"],I[2]).reshape(1,18)/d["zsd"] if soft_contact else np.empty((0,18))
        return np.vstack([design(b,proj*wp[:,None,None]),np.kron(b,I)*wd,height,
            (np.kron(a,I)+design(v,force))*wa])
    return blocks


def solve(d, spin, cal, weight, prior):
    blocks = objective(d, spin, cal, weight, prior)
    fit = least_squares(blocks,d["controls"].ravel(),jac=lambda x,*_:blocks(x,True),
                        args=(False,),method="lm",max_nfev=80)
    c = fit.x.reshape(6,3)
    valid = fit.success and np.all(((d["b"]@c-d["center"])@d["rot"][2])>0)
    return (c if valid else d["controls"]), bool(valid)


def run(split, settings, cal, contacts, prior, shuffled=None):
    rows = []
    for line in open(split+".jsonl"):
        r = json.loads(line)
        key = r["id"]
        if not r["supported"] or r["spin_label"] is None:
            continue
        if split=="validation" and int.from_bytes(hashlib.sha256(key.encode()).digest()[:4],"big")%5:
            continue
        curve = Curve(r["supported"])
        contact = contacts[key]
        if not visible_event(r,curve,contact):
            continue
        d = inputs(r,curve,contact)
        t, _, truth = incoming(r,curve)
        basis = BASIS((t-curve.start)/curve.span)
        for arm, weight in settings:
            if arm == "shuffled":
                spin = shuffled[key, r["region"]]
            else:
                spin = dict(drag=[0.,0.], labeled=r["spin_label"], predicted=r["spin_predicted"])[arm]
            controls, ok = solve(d,spin,cal,weight,prior)
            scores = metrics(basis@controls,truth,t[-1]-t[0],None,None)
            rows.append(dict(shot=key,region=r["region"],arm=arm,weight=weight,frames=len(t),
                        high=bool(np.linalg.norm(r["spin_label"])>=cal["high_spin"]),ok=ok,**scores))
    return rows


def summary(rows):
    return dict(shots=len({r["shot"] for r in rows}),views=len(rows),failed=sum(not r["ok"] for r in rows),
                **{k:np.percentile([r[k] for r in rows],[50,90]).tolist() for k in ("path_m","speed_kmh")})


def main():
    cal = calibrate()
    contacts = json.loads(Path("../bounce-plane/contacts.json").read_text())
    prior = json.loads(Path("../bounce-plane/results.json").read_text())["prior_sd"]["offset"]
    weights = [0.01,0.1,1.,10.]
    val = run("validation", [(arm,w) for arm in ("drag","labeled") for w in weights],cal,contacts,prior)
    grid = {arm:{w:summary([r for r in val if r["arm"]==arm and r["weight"]==w])
                 for w in weights} for arm in ("drag","labeled")}
    # Select with drag alone for a strong matched control (equal relative weight for path and speed).
    def objective(w):
        g = grid["drag"]
        return sum(g[w][k][0]/g[1.][k][0] for k in ("path_m","speed_kmh"))
    w = min(weights,key=objective)
    def test(arms):
        return run("test",[(a,w) for a in arms],cal,contacts,prior)
    rows = test(["drag","labeled"])
    def stats(arm,high=False):
        return summary([r for r in rows if r["arm"]==arm and (not high or r["high"])])
    if all(stats("labeled")[k][0]<stats("drag")[k][0] for k in ("path_m","speed_kmh")):
        rows.extend(test(["predicted"]))
    arms = sorted({r["arm"] for r in rows})
    report = dict(calibration=cal,validation=grid,weight=w,
                  all={a:stats(a) for a in arms},high_spin={a:stats(a,True) for a in arms})
    Path("magnus-results.json").write_text(json.dumps(report,indent=2)+"\n")
    with open("magnus-views.csv","w") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
