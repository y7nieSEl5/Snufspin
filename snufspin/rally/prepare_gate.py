import numpy as np

from .data import labels, nearest
from .features import RATE, encode_path


def bodies(pose, r, t):
    body = None
    if pose:
        assert pose["video_sha256"] == r["video_sha256"]
        pt = np.array(pose["timestamps_s"])
        body = np.zeros((len(pt), 2, 4))
        for i, f in enumerate(pose["frames"]):
            for p in f["near"] + f["far"]:
                if p["visible"] and p.get("x_m") is not None:
                    l, a, b, c = p["box_xyxy_px"]
                    body[i, int(p["x_m"] > 11.885)] = [(l + b) / 2, c, c - a, 1]
        body = body[nearest(pt, t)]
    return body


def real(r, ref=None, pose=None):
    grid = (
        np.arange(int(np.ceil((2 * r["frame_times_s"][-1] - r["frame_times_s"][-2]) * RATE))) / RATE
    )
    t = np.array([s["time_s"] for s in r["samples"]])
    uv = np.array([s["pixel"] for s in r["samples"]])
    body = bodies(pose, r, t)
    x = encode_path(r["camera"], t, uv, grid, body)
    if ref:
        y = labels(grid, ref["truth"])
        for a, b in ref["unknown_s"]:
            y[(grid >= a) & (grid < b)] = -1
        for u in ref["approx_s"]:
            y[abs(grid - u) <= 0.1] = -1
    else:
        y = labels(grid, None)
        for j, kind in enumerate(("hit", "bounce")):
            events = [e for e in r["events"] if e["kind"] == kind]
            vals = labels(grid, [e["time_s"] for e in events if e.get("uncertain_s") is None])[:, 0]
            for a, b in r["coverage_s"].get(kind, []):
                use = (grid >= a) & (grid <= b)
                y[use, j] = vals[use]
            for e in events:
                if e.get("uncertain_s") is not None:
                    y[abs(grid - e["time_s"]) < 0.15, j] = -1
    return np.c_[x, y[:, :2]]
