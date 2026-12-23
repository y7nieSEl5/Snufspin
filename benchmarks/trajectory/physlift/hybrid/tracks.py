"""Uncapped sparse tracklet examples. One sequence per linked path, with source clocks."""

import gzip
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from data import LIVE, ROOT, STEREO, TAG, labels, nearest, read, rows
from dense import DIR, TILE_FLOOR, streams
from features import RATE, WIDTH, boxes, encode_path
from proposals import link, project
from simulate import downtime


def pack(cam, t, frames, pose=None, grid=None):
    """Rows are ragged in time. Track identity is the row, independent of detector order."""
    if grid is None:
        grid = np.arange(int(np.floor(t[-1] * RATE)) + 1) / RATE
    chunks = []
    for track in link(t, frames, cam["image_size_px"][0]):
        ix = np.array([i for i, _ in track])
        pts = np.array([p for _, p in track])
        ticks = t[ix]
        start = max(0, round(ticks[0] * RATE) - 1)
        end = min(len(grid), round(ticks[-1] * RATE) + 2)
        local = grid[start:end]
        x = encode_path(
            cam,
            ticks,
            pts[:, :2],
            local,
            pose[ix] if pose is not None else None,
            pts[:, 2],
            pts[:, 3],
        )
        j = np.searchsorted((ticks[1:] + ticks[:-1]) / 2, local)
        # Association truth follows the observation, never the entire linked fragment.
        chunks.append((start, x, pts[j, 4]))
    return grid, chunks


def store(key, grid, chunks, y, known, anchor):
    assert anchor.shape == (len(grid), WIDTH)
    sizes = np.array([len(x) for _, x, _ in chunks], int)
    starts = np.array([a for a, _, _ in chunks], int)
    np.savez(
        key,
        starts=starts,
        sizes=sizes,
        x=np.concatenate([x for _, x, _ in chunks]).astype("f"),
        active=np.concatenate([a for _, _, a in chunks]).astype(bool),
        y=y,
        known=known,
        anchor=anchor,
    )
    return len(chunks), len(grid), int(sizes.sum())


def detectors(k, r):
    d = DIR[k[0]] / k
    n = len(r["frame_times_s"])
    frames = [[] for _ in range(n)]
    lens = None
    if (d / "cal.json").exists():
        from lens import Lens

        lens = Lens.from_calibration(read(d / "cal.json"), r["camera"]["image_size_px"])
    for src, path in enumerate(
        [
            d / "candidates.json",
            Path(k + ".tile"),
            (d / "zoom.json" if (d / "zoom.json").exists() else Path(k + ".zoom")),
        ]
    ):
        cache = read(path)
        assert cache["video_sha256"] == r["video_sha256"]
        if src == 1 and cache.get("floor") != TILE_FLOOR:
            raise ValueError("Rescan tiled peaks with the required heatmap floor")
        points = cache["blobs"]
        assert len(points) == n
        if lens:
            points, _ = lens.candidates(points, {})
        accepted = 0
        for frame, extra in zip(frames, points):
            for x, y, mass in extra:
                if any((x - a) ** 2 + (y - b) ** 2 <= 49 for a, b, *_ in frame):
                    continue
                frame.append((x, y, mass, src / 3, False))
                accepted += 1
        print(k, path.name, accepted, flush=True)
    return frames


def prepare_real(k):
    r = source[k]
    frames = detectors(k, r)
    t = np.asarray(r["frame_times_s"])
    # P2/P3 use the exact archived selected path, not the live replay base variant.
    anchor = np.load(k + ".npy")[:, :WIDTH] if k[0] in "pt" else np.load(k + ".anchor.npy")
    grid = np.arange(len(anchor)) / RATE
    grid, chunks = pack(r["camera"], t, frames, np.load(k + ".body.npy"), grid)
    ref = refs[k]
    y = labels(grid, ref["truth"])[:, :2]
    for a, b in ref["unknown_s"]:
        y[(grid >= a) & (grid < b)] = -1
    for u in ref["approx_s"]:
        y[abs(grid - u) <= 0.1] = -1
    print(
        "real",
        k,
        *store("paths-" + k, grid, chunks, y, np.zeros(len(grid), bool), anchor),
        flush=True,
    )


def background(cam, t, rng):
    # Transfer contiguous donor observations in angular image coordinates.
    eligible = [w for w in donors if w[2][-1] >= t[-1]]
    _, original, clock, frames = eligible[rng.integers(len(eligible))]
    q = t + rng.uniform(0, clock[-1] - t[-1])
    selected = nearest(clock, q)
    out = [[] for _ in t]
    ratio = np.array(cam["focal_px"]) / original["focal_px"]
    for i, j in enumerate(selected):
        for x, y, m in frames[j]:
            p = ([x, y] - np.array(original["principal_px"])) * ratio + cam["principal_px"]
            if np.all((p >= 0) & (p < cam["image_size_px"])):
                out[i].append((*p, m, 0.0, False))
    return out


def neighboring_track(cam, t, donor, lateral, rng):
    """Reproject a different rally into the host camera, on the host exposure clock."""
    flight = dict(donor["flight_states"])
    clean = [
        s for s in donor["samples"] if s["clean"] and round(s["time_s"] * donor["fps"]) in flight
    ]
    if len(clean) < 6:
        return None
    clock = np.array([s["time_s"] for s in clean])
    xyz = np.array([flight[round(u * donor["fps"])][:3] for u in clock])
    xyz[:, 1] += lateral
    # Align the shorter clip inside the longer one; retain the donor's cadence and gaps.
    slack = t[-1] - (clock[-1] - clock[0])
    origin = rng.uniform(min(0, slack), max(0, slack)) - clock[0]
    clock += origin
    ix = nearest(t, clock)
    xy, depth = project(cam, xyz)
    xy += rng.normal(size=xy.shape)
    valid = (
        (clock >= t[0])
        & (clock <= t[-1])
        & (depth > 0)
        & np.all((xy >= 0) & (xy < cam["image_size_px"]), axis=1)
    )
    # A faster donor may contribute several samples to one host exposure.
    ix, xy = ix[valid], xy[valid]
    unique, first = np.unique(ix, return_index=True)
    if len(unique) < 6:
        return None
    hits = np.array([e["time_s"] + origin for e in donor["events"] if e["kind"] == "hit"])
    hits = hits[(hits >= t[0]) & (hits <= t[-1])]
    hits = hits[np.array([np.min(abs(t[unique] - h)) <= 0.10 for h in hits], dtype=bool)]
    if not len(hits):
        return None
    return unique, xy[first], hits


def inject_neighbor(i, host, t, frames):
    rng = np.random.default_rng(18121 + i)
    for _ in range(8):
        donor = neighbor_pool[rng.integers(len(neighbor_pool))]
        if donor["rally_id"] == host["rally_id"]:
            continue
        lateral = rng.choice([-1, 1]) * rng.uniform(14, 18)
        track = neighboring_track(host["camera"], t, donor, lateral, rng)
        if track is None:
            continue
        ix, xy, hits = track
        for j, p in zip(ix, xy, strict=True):
            frames[j].append((*p, rng.choice(masses), 0.0, False))
            rng.shuffle(frames[j])
        return ix, xy, hits, lateral, rng.random() < 0.20
    return None


def latch_anchor(anchor, cam, grid, t, pose, ix, xy):
    # Encode each visible run independently, without a fictitious jump between courts.
    for indices in np.split(np.arange(len(ix)), np.flatnonzero(np.diff(t[ix]) > 0.3) + 1):
        times = t[ix[indices]]
        mask = (grid >= times[0] - 0.5 / RATE) & (grid <= times[-1] + 0.5 / RATE)
        anchor[mask] = encode_path(cam, times, xy[indices], grid[mask], pose[ix[indices]])


def generate(item):
    i, r = item
    rng = np.random.default_rng(421 + i)
    fps = r["fps"]
    flight = dict(r["flight_states"])
    last = max(
        max(flight, default=0),
        round(max(s["time_s"] for s in r["samples"]) * fps),
        round(max((e["time_s"] for e in r["events"]), default=0) * fps),
    )
    t = np.arange(last + 1) / fps
    cam = r["camera"]
    frames = background(cam, t, rng)
    hits, bounces = [
        [e["time_s"] for e in r["events"] if e["kind"] == kind] for kind in ("hit", "bounce")
    ]
    keep = np.ones(len(t), bool)
    for h in hits:
        if rng.random() < 0.4:
            side = rng.choice([-1, 1])
            for u in (h, h + 0.45 * side):
                keep[((t - u) * side >= 0) & ((t - u) * side < 0.14)] = False
    selected = {}
    for s in r["samples"]:
        j = round(s["time_s"] * fps)
        active = s["clean"] and j in flight
        if active:
            if not keep[j]:
                continue
            xy, z = project(cam, flight[j][:3])
            if z <= 0:
                continue
            xy = xy + rng.normal(size=2)
        else:
            xy = np.array(s["pixel"])
        if np.all((xy >= 0) & (xy < cam["image_size_px"])):
            selected[j] = xy
            frames[j].append((*xy, rng.choice(masses), 0.0, active))
            rng.shuffle(frames[j])
    pose = boxes(cam, r["events"], t, rng)
    neighbor = inject_neighbor(i, r, t, frames) if neighbor_pool else None
    grid, chunks = pack(cam, t, frames, pose)
    # Same noisy simulator measurements, including wrong detections, before overlay.
    ix = np.array(sorted(selected), dtype=int)
    anchor = encode_path(cam, t[ix], [selected[j] for j in ix], grid, pose[ix])
    if neighbor is not None and neighbor[-1]:
        latch_anchor(anchor, cam, grid, t, pose, neighbor[0], neighbor[1])
    if chunks:
        store(
            f"hy-{i}",
            grid,
            chunks,
            labels(grid, hits, bounces)[:, :2],
            np.ones(len(grid), bool),
            anchor,
        )
    if neighbor is None:
        return i, 0.0, 0, 0, 0, False
    ix, _, other_hits, lateral, latched = neighbor
    isolated = sum(all(abs(u - h) > 0.20 for h in hits) for u in other_hits)
    return i, lateral, len(ix), len(other_hits), isolated, latched


def stereo():
    clips = {
        r["id"]: r
        for r in rows(ROOT / "snufspin-physlift.0Aj0Zd/motion.jsonl")
        if r["id"][:2].isdigit()
    }
    rng = np.random.default_rng(211)
    count = total = 0
    for split in ("validation", "test"):
        for r in read(STEREO / f"{split}-reference.json").values():
            if r["day"] == "22":
                continue
            for side in "WE":
                clip = clips[r["day"] + side + "-" + str(r["window"])]
                cam = clip["camera"]
                clock = np.array(clip["frame_times_s"])
                times = np.array(r["time_s"]) + r["west_start_s"] - clip["origin"]
                ids = nearest(clock, times)
                assert max(abs(clock[ids] - times)) < 0.011
                a, b = ids.min(), ids.max() + 1
                t = clock[a:b] - clock[a]
                frames = background(cam, t, rng)
                xy, _ = project(cam, r["xyz_m"])
                truth = dict(zip(ids - a, xy))
                obs = {s["time_s"]: s["pixel"] for s in clip["samples"]}
                known = np.zeros(len(t), bool)
                for j, u in enumerate(clock[a:b]):
                    if u not in obs:
                        continue
                    p = obs[u]
                    known[j] = j in truth and np.linalg.norm(p - truth[j]) < 12
                    frames[j].append((*p, rng.choice(masses), 0.0, known[j]))
                    rng.shuffle(frames[j])
                    total += int(known[j])
                    count += int(known[j] and len(frames[j]) > 1)
                grid, chunks = pack(cam, t, frames)
                ix = [j for j, u in enumerate(clock[a:b]) if u in obs]
                anchor = encode_path(cam, t[ix], [obs[clock[a + j]] for j in ix], grid)
                store(
                    "pair-" + r["id"] + side,
                    grid,
                    chunks,
                    labels(grid, None)[:, :2],
                    known[nearest(t, grid)],
                    anchor,
                )
    print("stereo competing", count, total, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "real":
        source = streams()
        refs = read(LIVE / "meta.json")["refs"]
        with gzip.open(ROOT / "snufspin-attribution.EJmbtr/overnight/full.gz") as f:
            for q in map(json.loads, f):
                k = q["k"]
                if k in refs:
                    from prepare_gate import bodies, real

                    if k[0] not in "pt":
                        np.save(k + ".anchor", real(source[k], refs[k], q["pose"])[:, :WIDTH])

                    np.save(
                        k + ".body",
                        bodies(q["pose"], source[k], np.array(source[k]["frame_times_s"])),
                    )
        with Pool(6) as pool:
            pool.map(prepare_real, sys.argv[2:] or sorted(refs))
    else:
        donors = list(downtime("train"))
        masses = np.array([p[2] for _, _, _, frames in donors for f in frames for p in f])
        if sys.argv[1] == "stereo":
            stereo()
        else:
            from itertools import islice

            import csv

            examples = list(islice(rows(TAG / "auxrun/data/train.jsonl"), int(sys.argv[1])))
            neighbor_pool = (
                []
                if "--no-neighbors" in sys.argv
                else [r for r in examples if any(e["kind"] == "hit" for e in r["events"])]
            )
            with Pool(8) as pool:
                stats = sorted(pool.imap_unordered(generate, enumerate(examples)))
            with open("neighbor_exposure.csv", "w", newline="") as fp:
                writer = csv.writer(fp, lineterminator="\n")
                writer.writerow(
                    ["index", "lateral_m", "ticks", "contacts", "isolated_contacts", "latched"]
                )
                writer.writerows(stats)
