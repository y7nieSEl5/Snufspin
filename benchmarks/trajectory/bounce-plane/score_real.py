"""Apply the same frozen range offset to visually marked contacts in the Mar 9 clips."""
import json
from pathlib import Path

import numpy as np

from refinement import adjust, estimate
from score import DT, distance

DATA = Path.home() / "Projects/snufspin-burn"


class SampledCurve:
    def __init__(self, samples):
        self.times = np.array([s["time_s"] for s in samples])
        self.path = np.array([[s[k] for k in ("x_m", "y_m", "z_m")] for s in samples])
        self.velocity = np.array([s["velocity_m_s"] for s in samples])

    def at(self, time):
        # Only the end tangent is needed beyond support. Interior queries fall on a frame.
        i = int(np.argmin(abs(self.times-time)))
        assert time >= self.times[-1] or abs(time-self.times[i]) < 2e-6
        return self.path[i] + (time-self.times[i]) * self.velocity[i], self.velocity[i]


def score():
    source = json.loads((DATA / "outputs/trajectory-stereo/mar9/results.json").read_text())
    prior = json.loads(Path("results.json").read_text())["prior_sd"]["offset"]
    results = {}
    for name, truth in source["shots"].items():
        input_shot = json.loads((DATA / f"data/{name}-input.json").read_text())
        track = json.loads(Path(f"real/{name}.json").read_text())["metric_track"]
        marked = next(e["primary_frame"] for e in source["events"] if e["shot"]==name and e["event"]=="bounce")
        timeline = {s["frame"]:s["time_s"] for s in input_shot["score_frames"]}
        result = results[name] = {"marked_frame": marked, "reason": track["unresolved_reason"]}
        if not track["samples"]:
            continue
        curve = SampledCurve(track["samples"])
        assert not truth["fits"]["estimated_wasb"]["court_symmetry_rotated"]
        origin = np.array(input_shot["camera"]["position_m"])
        lookup = {s["frame"]:i for i,s in enumerate(track["samples"])}
        shared = [r for r in truth["reference"] if r["primary_frame"] in lookup]
        frames = [r["primary_frame"] for r in shared]
        xyz = curve.path[[lookup[f] for f in frames]]
        ref = np.array([r["xyz_m"] for r in shared])
        elapsed = shared[-1]["time_s"] - shared[0]["time_s"]
        result.update(shared_frames=frames, last_detection_gap_s=timeline[marked]-input_shot["detections"][-1]["time_s"],
                      baseline_height_at_mark_m=curve.at(timeline[marked])[0][2], arms={})
        for arm, offset, soft in [("baseline",0,False),("marked_hard",0,False),("marked_soft",0,True),
                                  ("early_soft",-1,True),("late_soft",1,True)]:
            te = timeline.get(marked+offset,timeline[marked]+offset*DT)
            amount = 0. if arm == "baseline" else estimate(curve,origin,te,"offset",prior,DT*np.sqrt(7/12),soft)
            path = adjust(xyz,origin,"offset",amount)
            result["arms"][arm] = dict(path_m=float(np.sqrt(np.mean(np.sum((path-ref)**2,axis=1)))),
                                        speed_kmh=float(3.6*abs(distance(path)-distance(ref))/elapsed),
                                        range_offset_m=float(amount))
    return results


if __name__ == "__main__":
    Path("real/results.json").write_text(json.dumps(score(), indent=2))
