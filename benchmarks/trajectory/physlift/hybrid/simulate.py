"""Paired simulation arms using the same flight states, nominal times and event labels."""

import sys
from itertools import islice
from multiprocessing import Pool

import numpy as np

from data import TAG, labels, nearest, read, rows, save
from proposals import encode, project


def downtime(split):
    for r in rows(TAG / f"abcd/reviewed-final/{split}.jsonl"):
        key = r["id"]
        cache = read(TAG / f"abcd/{key}/track.json")
        from pathlib import Path

        raw = read(Path(key + ".json"))
        t = np.array(r["frame_times_s"])
        assert raw["video_sha256"] == cache["video_sha256"] == r["video_sha256"]
        assert np.allclose(t, cache["timestamps_s"][: len(t)], rtol=0, atol=1e-6)
        assert len(raw["blobs"]) == len(cache["timestamps_s"])
        assert not read(TAG / f"abcd/{key}/info.json")["cal"]["dist_coeffs"]
        for a, b in r["downtime_s"]:
            # Never extrapolate downtime, including across an unreviewed boundary.
            left, right = t.searchsorted([a, b])
            if right - left > 2:
                yield key, r["camera"], t[left:right] - t[left], raw["blobs"][left:right]


def inactive():
    for i, (key, cam, t, frames) in enumerate(downtime("test")):
        out = encode(cam, t, [[(*p, 0, False) for p in f] for f in frames])
        save(f"off-{key}-{i}", out, labels(t, [], [], 0))


def generate(item):
    index, r = item
    rng = np.random.default_rng(913 + index)
    fps = r["fps"]
    end = max(
        [s["time_s"] for s in r["samples"]]
        + [s["time_s"] for s in r["events"]]
        + [i / fps for i, _ in r["flight_states"]]
    )
    t = np.arange(int(np.ceil(end * fps)) + 1) / fps
    xyz = np.full((len(t), 3), np.nan)
    for i, state in r["flight_states"]:
        xyz[i] = state[:3]
    live = np.isfinite(xyz[:, 0])
    hits, bounces = [
        [e["time_s"] for e in r["events"] if e["kind"] == kind] for kind in ("hit", "bounce")
    ]
    y = labels(t, hits, bounces, live)
    frames = [[] for _ in t]
    detected = np.zeros(len(t), bool)
    for s in r["samples"]:
        i = round(s["time_s"] * fps)
        clean = s["clean"] and live[i]
        detected[i] |= clean
        frames[i].append((*s["pixel"], rng.choice(masses), 0, clean))
    save(f"base-{index}", encode(r["camera"], t, frames), y)
    eligible = [w for w in windows if w[2][-1] >= t[-1]]
    if not eligible:
        raise ValueError(f"No contiguous reviewed downtime for {end:.2f} seconds")
    key, cam, clock, clutter = eligible[rng.integers(len(eligible))]
    start = rng.uniform(0, clock[-1] - t[-1])
    frames = [[(*p, 0, False) for p in clutter[i]] for i in nearest(clock, start + t)]
    xy, depth = project(cam, xyz)
    # Replay simulator gaps, then hard examples. Match contact and noncontact gap shapes.
    keep = detected & (depth > 0) & (rng.random(len(t)) > np.where(depth > 20, 0.14, 0.04))
    for h in hits:
        if rng.random() < 0.45:
            length = rng.choice([0.06, 0.18])
            shift = 0 if length == 0.06 else rng.choice([-1, 1]) * 0.09
            for center in (h + shift, h + rng.choice([-1, 1]) * 0.4 + shift):
                keep[abs(t - center) < length] = False
    jitter = rng.normal(size=xy.shape) * np.where(y[:, :1] > 0.2, 4.0, 2.0)
    xy += jitter + 0.4 * np.roll(jitter, 1, 0)
    for i in np.flatnonzero(keep & (xy >= 0).all(1) & (xy < cam["image_size_px"]).all(1)):
        frames[i].append((*xy[i], rng.choice(masses), 0, True))
        rng.shuffle(frames[i])
    save(f"mix-{index}", encode(cam, t, frames), y, donor=key)


if __name__ == "__main__":
    if sys.argv[1] == "inactive":
        inactive()
    else:
        windows = list(downtime("train"))
        masses = np.array([p[2] for _, _, _, frames in windows for f in frames for p in f])
        print("donors", len(windows), sum(w[2][-1] for w in windows), len(masses), flush=True)
        with Pool(8) as pool:
            source = islice(rows(TAG / "auxrun/data/train.jsonl"), int(sys.argv[1]))
            list(pool.imap_unordered(generate, enumerate(source)))
