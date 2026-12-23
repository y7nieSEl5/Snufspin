"""Compare the actual clean pool and linker to the available D2/D4 ball clicks."""

import csv
from collections import defaultdict

import numpy as np

from data import POOL, read
from dense import DIR, streams
from fragment_audit import write
from tracks import detectors, link


def support(key, row, marks):
    from legs import project
    from lens import Lens

    clock = np.asarray(row["frame_times_s"])
    size = row["camera"]["image_size_px"]
    path = DIR[key[0]] / key / "cal.json"
    lens = Lens.from_calibration(read(path), size) if path.exists() else None
    tracks = link(clock, detectors(key, row), size[0])
    with np.load("paths-" + key + ".npz") as packed:
        np.testing.assert_array_equal(
            packed["starts"], [max(0, round(clock[t[0][0]] * 60) - 1) for t in tracks]
        )
    points = defaultdict(list)
    for tid, track in enumerate(tracks):
        for i, p in track:
            points[i].append((tid, p[:2]))
    for ref, clicks in marks.items():
        ids = defaultdict(set)
        visible = set()
        contact = int(clicks[0]["contact"])
        for r in clicks:
            i = int(r["frame"])
            assert abs(clock[i] - float(r["time_s"])) < 0.0001
            visible.add(i)
            xy = project(lens, [p for _, p in points[i]])
            for (tid, _), (x, y) in zip(points[i], xy, strict=True):
                if np.hypot(x - float(r["x"]), y - float(r["y"])) <= 12:
                    ids[tid].add(i)
        seen = set().union(*ids.values())
        stats = dict(
            key=key,
            ref_s=ref,
            visible=len(visible),
            detected=len(seen),
            tracks=len(ids),
            longest=max(map(len, ids.values()), default=0),
            crosses=any(min(s) < contact < max(s) for s in ids.values()),
        )
        for side, frames in [
            ("before", {i for i in visible if i < contact}),
            ("after", {i for i in visible if i > contact}),
        ]:
            stats[side + "_visible"] = len(frames)
            stats[side + "_detected"] = len(frames & seen)
            stats[side + "_longest"] = max((len(s & frames) for s in ids.values()), default=0)
        yield stats


if __name__ == "__main__":
    rows = streams()
    marks = {k: defaultdict(list) for k in ("d2", "d4")}
    with (POOL / "distances.csv").open() as fp:
        for r in csv.DictReader(fp):
            key = r["case"].split("-")[0]
            if key in marks and r["live"] == "True" and r["status"] == "visible":
                marks[key][r["ref_s"]].append(r)
    write("support", [r for k in marks for r in support(k, rows[k], marks[k])])
