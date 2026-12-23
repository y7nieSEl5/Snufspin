"""Adapters for the frozen development archives. Run from an empty experiment directory."""

import csv
import gzip
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from proposals import K, encode, project

ROOT = Path.home() / "Projects"
TAG = ROOT / "snufspin-frame-tagger.CFaAGH"
LIVE = ROOT / "snufspin-motioneval.vHNMPD"
POOL = ROOT / "snufspin-ballpool.F2lBZ9"
STEREO = Path("/mnt/zhitai/lyf/caltennis-stereo.wBkJjY/stereo-final")


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as f:
        yield from map(json.loads, f)


def nearest(t, q):
    j = t.searchsorted(q).clip(1, len(t) - 1)
    return j - (abs(t[j - 1] - q) < abs(t[j] - q))


def people(pose, t):
    pt = np.array(pose["timestamps_s"])
    return [
        pose["frames"][j]["near"] + pose["frames"][j]["far"] if abs(pt[j] - u) < 0.04 else []
        for j, u in zip(nearest(pt, t), t)
    ]


def labels(t, hits, bounces=None, live=None):
    y = np.full((len(t), 3), -1.0, np.float32)
    for j, events in enumerate([hits, bounces]):
        if events is not None:
            y[:, j] = 0
            for u in events:
                y[:, j] = np.maximum(y[:, j], np.exp(-0.5 * ((t - u) / 0.035) ** 2))
    if live is not None:
        y[:, 2] = live
    return y


def save(key, out, y, **kwargs):
    assert np.isfinite(out["x"]).all()
    np.savez(key, **out, y=y, **kwargs)
    print(key, len(y), int(out["x"][:, :, 0].sum()), flush=True)


def real(blob):
    q = json.loads(blob)
    k = q["k"]
    if k not in refs:
        return
    t = np.array(q["ts"])
    cam, sha, clock = cams[k]
    assert q["pose"]["video_sha256"] == sha and np.allclose(t, clock)
    frames = [[(*p[:3], 0, False) for p in frame] for frame in q["blobs"]]
    out = encode(cam, t, frames, people(q["pose"], t))
    out["identity"][:] = -1
    ref = refs[k]
    y = labels(t, ref["truth"])
    for a, b in ref["unknown_s"]:
        y[(a <= t) & (t < b)] = -1
    for a in ref["approx_s"]:
        y[abs(t - a) <= 0.1] = -1
    save(k, out, y, hits=ref["truth"])


def reviewed(audit=None):
    # Match clicks in the native grid. Transform detections for ray computation only.
    from lens import Lens

    cases = {}
    for r in csv.DictReader((POOL / "distances.csv").open()):
        if r["live"] == "True":
            cases.setdefault(r["case"], []).append(r)
    for name, marks in cases.items():
        k = name.split("-")[0]
        d = POOL / "data" / k
        v = read(d / "views.json")
        track = v["views"]["base"][0]
        cam = track["camera"]
        lens = (
            Lens.from_calibration(read(d / "cal.json"), cam["image_size_px"])
            if (d / "cal.json").exists()
            else None
        )
        cache = read(d / "candidates.json")
        assert cache["video_sha256"] == track["video_sha256"]
        extra = [read(POOL / f"{s}/{k}.json") for s in ["tiles", "native"]]
        t = np.array([float(r["time_s"]) for r in marks])
        frames, visible, observed, contact = [], [], [], []
        for r, u in zip(marks, t):
            i = int(r["frame"])
            assert abs(track["frame_times_s"][i] - u) < 0.0001
            visible.append(r["status"] == "visible")
            contact.append(i - int(r["contact"]))
            frame = []
            for src, points in enumerate([cache["blobs"][i]] + [e.get(str(i), []) for e in extra]):
                uv = [p[:2] for p in points]
                for (x, y, s), p in zip(points, lens.points(uv) if lens else uv):
                    hit = visible[-1] and np.hypot(x - float(r["x"]), y - float(r["y"])) <= 12
                    if p is not None:
                        frame.append((*p, s, src, hit))
            frames.append(frame)
            observed.append(any(p[-1] for p in frame))
        out = encode(cam, t, frames, people(v["pose"], t))
        if audit is not None:
            audit(cam, t, frames, out)
        # Keep all equivalent slots, including duplicate detections across sources.
        good = np.zeros((len(t), K), bool)
        for i, f in enumerate(frames):
            for p in f:
                if p[-1]:
                    good[i] |= (out["pixels"][i] == p[:2]).all(1)
        save(
            "click-" + name,
            out,
            labels(t, None),
            good=good,
            visible=visible,
            observed=observed,
            side=contact,
        )


def stereo():
    clips = {
        r["id"]: r
        for r in rows(ROOT / "snufspin-physlift.0Aj0Zd/motion.jsonl")
        if r["id"][:2].isdigit()
    }
    for split in ("validation", "test"):
        for ref in read(STEREO / f"{split}-reference.json").values():
            if ref["day"] == "22":
                continue
            times = np.array(ref["time_s"]) + ref["west_start_s"]
            for side in "WE":
                clip = clips[ref["day"] + side + "-" + str(ref["window"])]
                cam = clip["camera"]
                clock = np.array(clip["frame_times_s"])
                ids = nearest(clock + clip["origin"], times)
                assert max(abs(clock[ids] + clip["origin"] - times)) < 0.011
                a, b = ids.min(), ids.max() + 1
                t = clock[a:b]
                obs = {s["time_s"]: s["pixel"] for s in clip["samples"]}
                frames = [[(*obs[u], 1.0, 0, False)] if u in obs else [] for u in t]
                out = encode(cam, t, frames)
                xy, _ = project(cam, ref["xyz_m"])
                dist = np.linalg.norm(out["pixels"][ids - a] - xy[:, None, :], axis=2)
                out["identity"][:] = -1
                ok = np.nan_to_num(dist, nan=999).min(1) < 12
                out["identity"][ids[ok] - a] = np.nanargmin(dist[ok], axis=1)
                save("st-" + ref["id"] + side, out, labels(t, None))


if __name__ == "__main__":
    if sys.argv[1] == "real":
        refs = read(LIVE / "meta.json")["refs"]
        cams = {
            r["id"][:-5]: (r["camera"], r["video_sha256"], r["frame_times_s"])
            for r in rows(LIVE / "live.jsonl")
            if r["id"].endswith("-base")
        }
        with (
            Pool(6) as pool,
            gzip.open(ROOT / "snufspin-attribution.EJmbtr/overnight/full.gz") as f,
        ):
            list(pool.imap_unordered(real, f))
        assert all(Path(k + ".npz").exists() for k in refs)
    elif sys.argv[1] == "click":
        reviewed()
    else:
        stereo()
