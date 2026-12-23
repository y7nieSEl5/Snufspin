"""Evaluate unchanged labels after generating proposals on each reviewed side."""

import csv
import json
from itertools import zip_longest
from pathlib import Path
import numpy as np
from legs import body_mask, project, propose
from lens import Lens


def read(p):
    return json.loads(p.read_bytes())


def interleave(groups, limit, same):
    """Round robin by rank, with no duplicate slots across sources."""
    out = []
    for row in zip_longest(*groups):
        for point in row:
            if point is None or any(same(point, x) for x in out):
                continue
            out.append(point)
            if len(out) == limit:
                return out
    return out


def budget(*groups):
    ordered = [g[np.argsort(-g[:, 2], kind="stable")] for g in groups]
    out = interleave(ordered, 32, lambda a, b: np.linalg.norm(a[:2] - b[:2]) <= 7)
    return np.array(out).reshape(-1, 3)


def cases():
    grouped = {}
    with open("distances.csv") as stream:
        for r in csv.DictReader(stream):
            if r["live"] == "True":
                grouped.setdefault(r["case"], []).append(r)
    return grouped


def inputs(key, rows):
    k = key.split("-")[0]
    folder = Path("data") / k
    data = read(folder / "views.json")
    track = data["views"]["base"][0]
    ts = np.array(track["frame_times_s"])
    pose = data["pose"]
    lens = (
        Lens.from_calibration(
            read(folder / "cal.json"), track["camera"]["image_size_px"]
        )
        if (folder / "cal.json").exists()
        else None
    )
    caches = [read(folder / f"{n}.json") for n in ("candidates", "zoom", "peaks")]
    assert all(c["video_sha256"] == track["video_sha256"] for c in caches)
    with np.load(folder / "pixels.npz") as f:
        assert str(f["video_sha256"]) == track["video_sha256"]
        np.testing.assert_allclose(f["times"], ts, atol=0.0001)
        motion = f["points"]
    crops = Path("tiles") / (k + ".json")
    extra = read(crops) if crops.exists() else None
    native = Path("native") / (k + ".json")
    alternate = read(native) if native.exists() else None
    result = {}
    for r in rows:
        i = int(r["frame"])
        assert abs(float(r["time_s"]) - ts[i]) < 0.0001
        wasb = np.asarray(
            [p[:3] for c in caches for p in c.get("blobs", c.get("weak"))[i]], float
        ).reshape(-1, 3)
        wasb[:, 2] = np.clip(wasb[:, 2], 0, 1)
        q = motion[i][motion[i, :, 2] >= 15]
        pixels = np.c_[project(lens, q[:, :2]), np.clip(q[:, 2] / 100, 0, 1)]
        j = int(np.argmin(abs(np.array(pose["timestamps_s"]) - ts[i])))
        f = pose["frames"][j]
        people = (
            f["near"] + f["far"] if abs(pose["timestamps_s"][j] - ts[i]) < 0.04 else []
        )
        masked = pixels[~body_mask(pixels[:, :2], people, lens)]
        pools = dict(
            wasb=wasb,
            motion=pixels,
            filtered=masked,
            union=np.vstack([wasb, pixels]),
            masked=np.vstack([wasb, masked]),
        )
        if extra is not None:
            tile = np.array(extra[str(i)], float).reshape(-1, 3)
            pools.update(tile=tile, extended=np.vstack([wasb, masked, tile]))
        if alternate is not None:
            new = np.array(alternate[str(i)], float).reshape(-1, 3)
            clean = new[~body_mask(new[:, :2], people, lens)]
            pools.update(
                native=new,
                clean=clean,
                baseline32=budget(wasb, masked),
                native32=budget(wasb, masked, clean),
            )
            if extra is not None:
                pools.update(
                    tile32=budget(wasb, masked, tile),
                    combined32=budget(wasb, masked, tile, clean),
                )
        result[i] = pools
    return ts, result


def hits(points, labels):
    return [
        i
        for i, p in points.items()
        if i in labels and np.linalg.norm(np.subtract(p, labels[i])) <= 12
    ]


def similar(a, b):
    return sum(
        np.linalg.norm(np.subtract(a[i], b[i])) <= 8 for i in a.keys() & b.keys()
    ) >= 0.65 * min(len(a), len(b))


def corroborated(groups):
    """Prefer paths with observations close to a second detector on several frames."""
    candidates = []
    for rank, row in enumerate(zip_longest(*groups)):
        for j, leg in enumerate(row):
            if leg is None:
                continue
            agreement = 0
            for i, others in enumerate(groups):
                if i == j:
                    continue
                agreement += max(
                    (
                        sum(
                            np.linalg.norm(np.subtract(leg[f], other[f])) <= 8
                            for f in leg.keys() & other.keys()
                        )
                        for other in others
                    ),
                    default=0,
                )
            candidates.append((agreement - rank, leg))
    ordered = [leg for _, leg in sorted(candidates, key=lambda x: -x[0])]
    return interleave([ordered], 8, similar)


def audit(key, rows):
    t, pools = inputs(key, rows)
    center = int(rows[0]["contact"])
    visible = {
        int(r["frame"]): [float(r["x"]), float(r["y"])]
        for r in rows
        if r["status"] == "visible"
    }
    result = {}
    split = {"separate": ("wasb", "filtered")}
    if "clean" in pools[center]:
        for pool in pools.values():
            pool["cadence"] = pool["clean"]
        if "tile" in pools[center]:
            split["dual"] = ("tile", "cadence")
    if "tile" in pools[center]:
        split["tile_separate"] = ("tile", "wasb", "filtered")
    if "clean" in pools[center] and "tile" in pools[center]:
        split["four_separate"] = ("tile", "wasb", "filtered", "clean")
        split["agreement"] = ("tile", "wasb", "filtered", "cadence")
    for name in [*pools[center], *split]:
        sources = split.get(name, (name,))
        near = [
            i
            for i, p in pools.items()
            if i in visible
            and any(
                np.any(np.linalg.norm(p[s][:, :2] - visible[i], axis=1) <= 12)
                for s in sources
            )
        ]
        rec = dict(
            visible=len(visible),
            frames=len(near),
            center=int(center in near),
            points=sum(len(p[s]) for p in pools.values() for s in sources),
            count=len(pools),
        )
        for label, sign in [("before", -1), ("after", 1)]:
            ids = sorted(i for i in pools if (i - center) * sign > 0)
            if name in split:
                groups = [result[s][label]["legs"] for s in sources]
                obs = (
                    corroborated(groups)
                    if name == "agreement"
                    else interleave(groups, 8, similar)
                )
            else:
                legs = propose(
                    t[ids] - t[center],
                    [pools[i][name] for i in ids],
                    cadence=name == "cadence",
                )
                obs = [{ids[j]: v for j, v in leg.items()} for leg in legs]
            overlap = [len(hits(leg, visible)) for leg in obs]
            rec[label] = dict(
                available=sum(i in near for i in ids),
                support=overlap,
                length=list(map(len, obs)),
                legs=obs,
            )
        result[name] = rec
    return result


def summary(results):
    out = {}
    for name in next(iter(results.values())):
        items = [r[name] for r in results.values()]
        record = {
            k: sum(x[k] for x in items) for k in ("frames", "center", "points", "count")
        }
        for n in (0, 1, 4, 8):

            def success(side):
                if not n:
                    return side["available"] >= 3
                return any(
                    h >= 3 and 2 * h >= length
                    for h, length in zip(side["support"][:n], side["length"])
                )

            sides = [[success(x[d]) for d in ("before", "after")] for x in items]
            record[str(n)] = [int(np.sum(sides)), sum(map(all, sides))]
        out[name] = record
    return out


if __name__ == "__main__":
    results = {k: audit(k, r) for k, r in cases().items()}
    report = summary(results)
    assert (
        len(results) == 12
        and sum(v["wasb"]["visible"] for v in results.values()) == 178
    )
    assert [report[n]["frames"] for n in ("wasb", "motion", "union")] == [55, 104, 109]
    print(json.dumps(report))
    for k, v in results.items():
        print(
            k,
            *[
                n
                + ":"
                + ",".join(
                    str(max(x[d]["support"], default=0)) for d in ("before", "after")
                )
                for n, x in v.items()
            ],
        )
    Path("audit.json").write_text(
        json.dumps(dict(report=report, results=results), allow_nan=False)
    )
