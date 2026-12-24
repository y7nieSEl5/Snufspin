"""Make clock-aligned inference inputs. All reference events stay outside inference."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def rows(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def write(out, row):
    print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out)


def pilot_inputs(space):
    for key in ("mar4", "mar9", "oct2"):
        pose = next(space.glob(f"outputs/caltennis-review*/data/players/{key}/players.json"))
        times = json.loads(pose.read_text())["timestamps_s"]
        for row in rows(space/f"verify-{key}/tracks.jsonl"):
            suffix = row["id"].split("_")[-1]
            if suffix in ("base", "branch"):
                yield dict(row, id=f"{key}-{suffix}", frame_times_s=times)


def stereo_inputs(stereo):
    audit = json.loads((stereo/"audit.json").read_text())
    for split in ("validation", "test"):
        refs = json.loads((stereo/f"{split}-reference.json").read_text())
        for day, start in sorted({(r["day"], r["window"]) for r in refs.values()}):
            meta = audit[day]
            for side, cam in zip("WE", meta["cameras"]):
                name = f"{day}{side}-{start}"
                data = np.load(stereo.parent/"tracks"/f"{name}-90.npy")
                clock = meta["clock"]
                assert "source_mapping" not in clock
                if side == "E":
                    data[:, 0] = (data[:, 0]-clock["offset_s"])/(1+clock["drift"])
                origin = float(data[0, 0])
                data[:, 0] -= origin
                good = np.all((data[:, 1:] >= 0) & (data[:, 1:] < cam["image_size_px"]), axis=1)
                samples = [dict(time_s=t, pixel=[x, y]) for t,x,y in data[good]]
                yield dict(id=name, camera=cam, frame_times_s=data[:, 0].tolist(),
                           origin=origin, samples=samples)


def reviewed(space):
    base = {r["id"]: r for r in rows(space.parent/"tracks.jsonl")}
    with gzip.open(space.parent/"full.gz", "rt") as stream:
        for record in map(json.loads, stream):
            key = record["k"]
            if key in ("mar4", "mar9", "oct2", "e3", "d3"):
                continue
            yield dict(base[key+"_base"], id=key, frame_times_s=record["ts"])


def prepare(space, stereo, aux, out):
    with out.open("w") as f:
        for source in (pilot_inputs(space), reviewed(space), stereo_inputs(stereo)):
            for r in source:
                write(f, r)
        for r in rows(aux.parent/"activity-v6/audit-stereo/full/intervention.jsonl"):
            if r["id"].endswith(("-original", "-extend", "-projected", "-external")):
                write(f, r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("space", "stereo", "aux", "output"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    prepare(a.space, a.stereo, a.aux, a.output)
