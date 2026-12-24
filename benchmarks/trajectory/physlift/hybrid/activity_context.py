"""Pose on the video clock and partial in-play supervision on the 60 Hz event clock."""

import gzip
import json
from itertools import islice
from pathlib import Path

import numpy as np

from hand_toss import exposures, partner_arc, throw_path
from data import LIVE, ROOT, TAG, labels, nearest, read, rows
from features import RATE, CONTACT_RADIUS, encode_path
from prepare_gate import bodies, real
from proposals import project
from tracks import pack, store

# Visibility, calibrated foot speed, aspect, torso verticality, wrist validity,
# wrist speed, wrist reach, wrist excursion per side, then two-side coverage and motion.


def activity(pose, grid):
    times = np.asarray(pose["timestamps_s"])
    features = np.zeros((len(times), 2, 8), np.float32)
    history = {}
    for i, (frame, t) in enumerate(zip(pose["frames"], times, strict=True)):
        for p in frame["near"] + frame["far"]:
            if not p["visible"] or p["x_m"] is None:
                continue
            side = int(p["x_m"] > 11.885)
            xy = np.array([p["x_m"], p["y_m"]])
            l, top, r, b = p["box_xyxy_px"]
            h = max(b - top, 1)
            joints = np.array(p["keypoints"])
            shoulders, hips = joints[5:7], joints[11:13]
            upright = 0
            if min(shoulders[:, 2].min(), hips[:, 2].min()) >= 0.35:
                torso = hips[:, :2].mean(0) - shoulders[:, :2].mean(0)
                upright = torso[1] / max(np.linalg.norm(torso), 1)
            wrist = (joints[9:11, :2] - shoulders[:, :2]) / h
            valid = np.minimum(joints[9:11, 2], shoulders[:, 2]) >= 0.35
            slot = history.setdefault((side, p["track_id"]), [])
            if slot and t - slot[-1][0] > 0.08:
                slot.clear()
            while slot and t - slot[0][0] > 0.24:
                slot.pop(0)
            speed = foot = excursion = 0
            for stamp, point, past, mask in slot:
                gap = t - stamp
                usable = valid & mask
                delta = np.linalg.norm(past[usable] - wrist[usable], axis=1).max(initial=0)
                excursion = max(excursion, delta)
                if 0.045 <= gap <= 0.095:
                    speed = max(speed, delta / gap)
                    foot = max(foot, np.linalg.norm(point - xy) / gap)
            slot.append((t, xy, wrist, valid))
            row = [
                1,
                min(foot / 8, 1),
                min((r - l) / h, 2),
                upright,
                valid.any(),
                min(speed / 8, 1),
                np.linalg.norm(wrist[valid], axis=1).max(initial=0),
                min(excursion, 2),
            ]
            # Preserve the strongest swing in doubles.
            if not features[i, side, 0] or row[5] > features[i, side, 5]:
                features[i, side] = row
    j = nearest(times, grid)
    features = features[j]
    features[abs(times[j] - grid) > 0.045] = 0
    return np.column_stack(
        [features.reshape(-1, 16), features[:, :, 0].min(1), features[:, :, 1].min(1)]
    )


def supervision(grid, hits, valid):
    live = np.full(len(grid), -1, np.float32)
    offset = np.full(len(grid), np.nan, np.float32)
    if len(hits):
        hits = np.sort(hits)
        j = np.searchsorted((hits[1:] + hits[:-1]) / 2, grid)
        delta = hits[j] - grid
        live[(abs(delta) <= 0.25) & valid] = 1
        use = (abs(delta) <= CONTACT_RADIUS) & valid
        offset[use] = delta[use] / CONTACT_RADIUS
    return live, offset


def save(key, live, offset, pose=None):
    fields = dict(live=live, offset=offset)
    if pose is not None:
        fields["activity"] = pose
    folder = Path("context")
    folder.mkdir(exist_ok=True)
    np.savez(folder / key, **fields)


def net_targets(grid, row):
    events = [e for e in row["events"] if e["kind"] == "net"]
    exact = [e["time_s"] for e in events if e.get("uncertain_s") is None]
    values = labels(grid, exact)[:, 0]
    valid = np.zeros(len(grid), bool)
    for a, b in row["coverage_s"].get("net", []):
        valid |= (grid >= a) & (grid <= b)
    for event in events:
        if event.get("uncertain_s") is not None:
            valid[abs(grid - event["time_s"]) <= 0.15] = False
    return np.where(valid, values, -1)


def auxiliary(row):
    key = row["id"]
    pose = read(Path(key + ".pose"))
    raw = read(Path(key + ".json"))
    assert pose["video_sha256"] == raw["video_sha256"] == row["video_sha256"]
    t = np.array(row["frame_times_s"])
    np.testing.assert_allclose(t, pose["timestamps_s"][: len(t)], atol=1e-6, rtol=0)
    body = bodies(pose, row, t)
    xy = {s["time_s"]: s["pixel"] for s in row["samples"]}
    data = real(row, pose=pose)
    grid = np.arange(len(data)) / RATE
    y = np.column_stack([data[:, -2:], net_targets(grid, row)])
    valid = y[:, 0] >= 0
    hits = [
        e["time_s"] for e in row["events"] if e["kind"] == "hit" and e.get("uncertain_s") is None
    ]
    live, offset = supervision(grid, hits, valid)
    # Leave the uncertain boundary collars outside live supervision.
    for a, b in row["downtime_s"]:
        quiet = (grid >= a + 0.15) & (grid < b - 0.15) & (live != 1)
        live[quiet] = 0
        y[quiet, 0] = 0
    dense = activity(pose, grid)
    for augmented in (False, True):
        frames = [[(*p, 0, False) for p in f] for f in raw["blobs"][: len(t)]]
        selected = xy.copy()
        if augmented:
            # Add short tosses and low pickup arcs beside a visible player's foot.
            rng = np.random.default_rng(9000 + int(key[-1]))
            for a, b in row["downtime_s"]:
                for start in np.arange(a + 0.5, b - 1.7, 2.1):
                    j = t.searchsorted(start)
                    players = [
                        p
                        for s in ("near", "far")
                        for p in pose["frames"][j][s]
                        if p["visible"] and p.get("x_m") is not None
                    ]
                    if not players:
                        continue
                    p = players[rng.integers(len(players))]
                    if rng.random() < 0.5:
                        origin = np.array([p["x_m"], p["y_m"]])
                        duration, delta = partner_arc(origin, rng)
                        use = (grid >= start) & (grid < start + duration)
                        if not np.all((live[use] == 0) & (y[use, 0] == 0)):
                            continue
                        ix = np.arange(j, t.searchsorted(start + duration))
                        xyz = throw_path(origin, delta, duration, t[ix] - start)
                        xy_pass, seen = exposures(row["camera"], xyz, rng)
                        for tick, point in zip(ix[seen], xy_pass[seen], strict=True):
                            frames[tick].append((*point, 2.0, 0.0, False))
                            selected[t[tick]] = point
                        continue
                    toss = rng.random() < 0.5
                    dur = rng.uniform(0.8, 1.3) if toss else rng.uniform(0.5, 1.0)
                    for i in range(j, t.searchsorted(start + dur)):
                        u = (t[i] - start) / dur
                        # Ballistic hand toss or smooth lift from ground to waist.
                        z = (
                            0.9 + 4.905 * dur**2 * u * (1 - u)
                            if toss
                            else 0.05 + 0.95 * u**2 * (3 - 2 * u)
                        )
                        pixel, depth = project(
                            row["camera"],
                            [
                                p["x_m"] + 0.4 * u,
                                p["y_m"] + 0.35,
                                z,
                            ],
                        )
                        if depth > 0 and np.all(
                            (pixel >= 0) & (pixel < row["camera"]["image_size_px"])
                        ):
                            frames[i].append((*pixel, 2.0, 0.0, False))
                            selected[t[i]] = pixel
        clock = np.array(sorted(selected))
        anchor = encode_path(
            row["camera"],
            clock,
            [selected[u] for u in clock],
            grid,
            body[nearest(t, clock)],
        )
        _, chunks = pack(row["camera"], t, frames, body, grid)
        name = "aux-" + key + ("-toss" if augmented else "")
        store(name, grid, chunks, y, np.zeros(len(grid), bool), anchor)
        save(name, live, offset, dense)


def prepare():
    refs = read(LIVE / "meta.json")["refs"]
    sources = {r["id"][:-5]: r for r in rows(LIVE / "live.jsonl") if r["id"].endswith("-base")}
    for r in rows(TAG / "abcd/reviewed-final/train.jsonl"):
        assert r["video_sha256"] not in {s["video_sha256"] for s in sources.values()}
        auxiliary(r)
    with gzip.open(ROOT / "snufspin-attribution.EJmbtr/overnight/full.gz") as f:
        for q in map(json.loads, f):
            k = q["k"]
            if k not in refs:
                continue
            assert q["pose"]["video_sha256"] == sources[k]["video_sha256"]
            with np.load("paths-" + k + ".npz") as d:
                grid = np.arange(len(d["y"])) / RATE
                ref = refs[k]
                hits = [
                    h
                    for h in ref["truth"]
                    if not any(a <= h < b for a, b in ref["unknown_s"])
                    and all(abs(h - u) > 0.1 for u in ref["approx_s"])
                ]
                live, offset = supervision(grid, hits, d["y"][:, 0] >= 0)
            save("paths-" + k, live, offset, activity(q["pose"], grid))
    count = len(list(Path().glob("hy-*.npz")))
    for i, r in enumerate(islice(rows(TAG / "auxrun/data/train.jsonl"), count)):
        key = f"hy-{i}"
        with np.load(key + ".npz") as d:
            grid = np.arange(len(d["y"])) / RATE
            begin, end = d.get("handoff_s", (-1.0, -1.0))
            lead = int(d.get("lead_frames", 0))
            start = float(d.get("toss_start_s", -1))
        hits = [e["time_s"] + lead / r["fps"] for e in r["events"] if e["kind"] == "hit"]
        live, offset = supervision(grid, hits, np.ones(len(grid), bool))
        flight = np.isin(
            np.rint(grid * r["fps"]).astype(int), [j + lead for j, _ in r["flight_states"]]
        )
        live[flight] = 1
        if begin >= 0:
            live[(grid >= begin) & (grid < end)] = 0
        if start >= 0:
            live[(grid >= start) & (grid <= hits[0])] = 1
        save(key, live, offset)


if __name__ == "__main__":
    prepare()
