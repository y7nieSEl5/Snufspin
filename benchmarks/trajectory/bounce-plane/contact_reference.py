"""Offline scorer-only truth and simulated event visibility from the original AD records."""
import json
from pathlib import Path

import numpy as np

from benchmarks.trajectory.ad_representations import read_flight
from benchmarks.trajectory.export_shot_model import COURT_OFFSET

ROOT = Path(__file__).resolve().parents[2]
DT = 1001 / 60000
RADIUS = 0.033


def build():
    roots = [ROOT / "data/ad-range-960/flights",
             *sorted((Path.home() / "Projects/snufspin-bench/data").glob("ad-*/flights"))]
    contacts = {}
    with (ROOT / "data/shots.jsonl").open() as shots:
        for line in shots:
            shot = json.loads(line)
            if shot["split"] == "train" or not shot["flight_supervision"]:
                continue
            key = shot["id"]
            filename = key.replace("/", "__") + ".npz"
            path = next(root / filename for root in roots if (root / filename).is_file())
            flight, reason = read_flight(key, path)
            assert reason is None
            with np.load(path) as raw:
                times = raw["times"]
                times = times - times[np.searchsorted(times, 0, side="right")]
                positions = raw["positions"] + COURT_OFFSET
            t = flight.duration
            frame = int(np.floor(t / DT))
            def at(query):
                assert times[0] <= query <= times[-1]
                return [float(np.interp(query, times, axis)) for axis in positions.T]
            contact = at(t)
            assert abs(contact[2] - RADIUS) < 1e-8
            assert np.allclose(flight.positions[-1] + COURT_OFFSET,
                               shot["trajectory"]["positions_m"][-1], atol=1e-6)
            assert 0 <= t - shot["trajectory"]["times_s"][-1] < 0.00401
            after = (frame + 1) * DT
            contacts[key] = dict(time=t, xy=contact[:2], floor_xyz=at(frame * DT),
                                 ceil_xyz=at(after) if after <= times[-1] else None)
    return contacts


if __name__ == "__main__":
    Path("contacts.json").write_text(json.dumps(build()))
