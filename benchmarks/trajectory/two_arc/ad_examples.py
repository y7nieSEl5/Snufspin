"""Extend a frozen AD export with observed rebound pixels and scorer-only 3D truth."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from benchmarks.trajectory.ad_representations import read_flight
from benchmarks.trajectory.export_shot_model import COURT_OFFSET, as_list, read_spins
from benchmarks.trajectory.sample_ad import REVISION

BOUNCE_PLANE = Path(__file__).resolve().parents[1] / "bounce-plane"
sys.path.insert(0, str(BOUNCE_PLANE))
from refinement import Curve, RADIUS
from score import DT, frame_times, visible_event

WINDOWS = {"50": .050, "100": .100, "150": .150, "300": .300,
           "450": .450, "600": .600, "full": np.inf}
G = np.array([0., 0., -9.80665])


def jsonl(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def write_line(stream, record):
    stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")


def linear_limit(times, values, indices, event):
    if len(indices) < 3:
        return None
    t = times[indices] - event
    return np.linalg.lstsq(np.column_stack((np.ones(len(t)), t)),
                          values[indices], rcond=None)[0][0]


def shot_reference(shot, path, rotations):
    key = shot["id"]
    flight, reason = read_flight(key, path)
    if flight is None:
        raise ValueError(f"{key}: frozen supervised flight has no contact ({reason})")
    with np.load(path, allow_pickle=False) as raw:
        times = raw["times"]
        positions = raw["positions"] + COURT_OFFSET
        velocity = raw["velocities"]
        bounces = np.atleast_1d(raw["bounces"])
    first = np.searchsorted(times, 0., side="right")
    start = times[first]
    times = times - start
    archived = shot["trajectory"]
    if not np.allclose(archived["times_s"], flight.times, atol=1e-7) or not np.allclose(
            archived["positions_m"], flight.positions + COURT_OFFSET, atol=1e-6):
        raise ValueError(f"{key}: source trajectory disagrees with frozen export")
    event = flight.duration
    positive = np.sort(bounces[np.isfinite(bounces) & (bounces > 0)]) - start
    impact = positive[0]
    end = min(times[-1], positive[1]) if len(positive) > 1 else times[-1]
    # The plane crossing and simulator impulse can fall in different sample
    # intervals. Exclude both intervals when estimating limits at impact.
    air = positions[:, 2] > RADIUS
    pre = np.flatnonzero((times >= max(0., event - .040)) &
                         (times < min(event, impact) - .0041) & air)
    post = np.flatnonzero((times > max(event, impact) + .0041) &
                          (times < event + .040) & (times < end) & air)
    if rotations is not None and rotations.shape != velocity.shape:
        rotations = None
    contact = at(times, positions, event)
    assert abs(contact[2] - RADIUS) < 1e-8
    before, after = {}, {}
    for record, indices in ((before, pre), (after, post)):
        v = linear_limit(times, velocity, indices, event)
        omega = linear_limit(times, rotations, indices, event) if rotations is not None else None
        record.update(velocity_m_s=None if v is None else as_list(v),
                      rotation_raw_rad_s=None if omega is None else as_list(omega))
    clock_frame = int(np.floor(event / DT))
    floor, ceil = clock_frame * DT, (clock_frame + 1) * DT
    post_mask = (times > event) & (times < end) & air
    # Include the crossing as an interpolation boundary for camera exposures.
    path_t = np.r_[event, times[post_mask]]
    path_p = np.vstack((contact, positions[post_mask]))
    info = dict(id=key, split=shot["split"], time_s=event, xy_m=as_list(contact[:2]),
                end_s=float(end), before=before, after=after,
                incoming=archived, outgoing=dict(times_s=as_list(path_t), positions_m=as_list(path_p)))
    visible = dict(time=event, floor_xyz=at(times, positions, floor),
                   ceil_xyz=at(times, positions, ceil) if ceil <= times[-1] else None)
    return info, visible, (times[first:], velocity[first:], None if rotations is None else rotations[first:])


def at(times, positions, query):
    return np.stack([np.interp(query, times, axis) for axis in positions.T], axis=-1)


def wrong_track(pixels, frames, size, seed):
    """Replace a contiguous measured run with a smooth synthetic distractor."""
    rng = np.random.default_rng(seed)
    for start in rng.permutation(max(0, len(pixels) - 2)):
        sel = slice(start, min(start + 5, len(pixels)))
        t = frames[sel] - frames[start]
        if np.any(np.diff(t) != 1):
            continue
        angle = rng.uniform(0., 2*np.pi)
        offset = size[0] / 1920 * rng.uniform(12., 35.) * np.array([np.cos(angle), np.sin(angle)])
        slope = (pixels[sel][-1] - pixels[start]) / t[-1]
        replacement = pixels[start] + offset + t[:, None] * (slope + rng.uniform(-2., 2., 2))
        if np.all((replacement >= 0.) & (replacement < size)):
            wrong = pixels.copy()
            wrong[sel] = replacement
            return wrong, frames[sel].tolist()
    return pixels, []


def view_examples(row, split, reference, visible):
    camera = row["render_camera"]
    size = np.array(camera["image_size_px"])
    marked = {k: dict(time_s=t, sigma_s=st, half_interval_s=0. if not st else 1.5*DT)
              for k, (t, st) in frame_times(row["id"], reference["time_s"]).items() if k != "round"}
    eligible = bool(row["supported"]) and row["spin_label"] is not None
    eligible = bool(eligible and visible_event(row, Curve(row["supported"]), visible))
    path = reference["outgoing"]
    event = reference["time_s"]
    last = path["times_s"][-1]
    frames = np.arange(int(np.floor(event / DT)) + 1, int(np.floor(last / DT)) + 1)
    xyz = at(path["times_s"], np.asarray(path["positions_m"]), frames * DT)
    view = (xyz - np.asarray(camera["position_m"])) @ np.asarray(camera["world_to_camera"]).T
    in_front = view[:, 2] > .01
    frames, view = frames[in_front], view[in_front]
    pixels = view[:, :2] / view[:, 2, None] * camera["focal_px"] + camera["principal_px"]
    inside = np.all((pixels >= 0.) & (pixels < size), axis=1)
    frames, pixels = frames[inside], pixels[inside]
    key = row["id"], row["region"]
    seed = int.from_bytes(sha256(f"two-arc-v1/{key}".encode()).digest()[:8], "big")
    wrong, wrong_frames = wrong_track(pixels, frames, size, seed)
    def observations(points):
        return [dict(frame=int(i), time_s=float(i * DT), pixel=as_list(p),
                     provenance="measured", confidence=None) for i, p in zip(frames, points)]
    # Keep the original incoming detections and confidence arrays unchanged.
    fit = {k: row[k] for k in ("id", "region", "camera", "detections", "confidence",
                                "spin_predicted", "raw", "supported")}
    fit.update(split=split, eligible=eligible, marks=marked,
               outgoing={"clean": observations(pixels), "wrong_track": observations(wrong)},
               windows={clock: {name: int(np.count_nonzero((frames*DT - m["time_s"] > 1e-8) &
                                                           (frames*DT - m["time_s"] <= width + 1e-8)))
                                for name, width in WINDOWS.items()} for clock, m in marked.items()})
    truth = dict(id=row["id"], region=row["region"], split=split, incoming_times_s=row["times"],
                 incoming_positions_m=row["reference"], wrong_frames=wrong_frames)
    return fit, truth


def spin_audit(rows):
    groups = defaultdict(list)
    for reference, (times, v, rotations) in rows:
        if rotations is None:
            continue
        direction = "+x" if v[0, 0] >= 0 else "-x"
        duration = reference["time_s"]
        indices = np.flatnonzero((times > .024) & (times < duration - .024))
        if len(indices) < 16:
            continue
        i = indices[np.linspace(0, len(indices) - 1, 16).round().astype(int)]
        a = (v[i+4] - v[i-4]) / (times[i+4] - times[i-4])[:, None] - G
        # Remove the component parallel to velocity, including quadratic drag.
        lift = a - v[i] * ((a*v[i]).sum(axis=1) / (v[i]*v[i]).sum(axis=1))[:, None]
        predicted = np.cross(rotations[i], v[i])
        before, after = reference["before"], reference["after"]
        if all(limit[k] is not None for limit in (before, after)
               for k in ("velocity_m_s", "rotation_raw_rad_s")):
            delta_v = np.subtract(after["velocity_m_s"], before["velocity_m_s"])
            delta_w = np.subtract(after["rotation_raw_rad_s"], before["rotation_raw_rad_s"])
            torque = np.cross([0., 0., -RADIUS], delta_v)
            # Rotational impulse per unit mass for a thin spherical shell.
            impact = (torque, 2./3 * RADIUS**2 * delta_w)
        else:
            impact = None
        groups[direction].append(((predicted, lift), impact))

    def summary(pairs):
        if not pairs:
            return None
        x, y = (np.concatenate([np.atleast_2d(pair[i]) for pair in pairs]) for i in (0, 1))
        scale = float(np.sum(x*y) / np.sum(x*x))
        dot = [float(np.sum(xx*yy)) for xx, yy in pairs]
        return dict(shots=len(pairs), coefficient=scale, positive=sum(d > 0 for d in dot),
                    negative=sum(d < 0 for d in dot),
                    signed_cosine=float(np.sum(x*y) / (np.linalg.norm(x)*np.linalg.norm(y))))
    return {direction: dict(magnus=summary([r[0] for r in group]),
                            impact=summary([r[1] for r in group if r[1] is not None]))
            for direction, group in sorted(groups.items())}


def export(args):
    args.output.mkdir(parents=True, exist_ok=True)
    shots = {shot["id"]: shot for shot in jsonl(args.shots) if shot["flight_supervision"]}
    roots, rotations = {}, {}
    for manifest in args.samples:
        revision, *ids = manifest.read_text().splitlines()
        if revision != REVISION:
            raise ValueError(f"unexpected archive revision in {manifest}")
        found = shots.keys() & set(ids)
        roots.update({key: manifest.parent / "flights" for key in found})
        rotations.update(read_spins(manifest, found))
    missing = shots.keys() - roots.keys()
    if missing:
        raise ValueError(f"raw AD data missing for {len(missing)} supervised shots")
    view_splits = {dump.stem for dump in args.dump}
    reports, contacts = [], {}
    with (args.output / "shot-reference.jsonl").open("w") as scorer:
        for key, shot in shots.items():
            path = roots[key] / (key.replace("/", "__") + ".npz")
            reference, visibility, motion = shot_reference(shot, path, rotations.get(key))
            write_line(scorer, reference)
            if shot["split"] == "train":
                reports.append((reference, motion))
            if shot["split"] in view_splits:
                contacts[key] = (reference, visibility)
    counts = Counter()
    for dump in args.dump:
        split = dump.stem
        with (args.output / f"{split}-observations.jsonl").open("w") as out, (
                args.output / f"{split}-view-reference.jsonl").open("w") as scorer:
            for row in jsonl(dump):
                reference, visible = contacts[row["id"]]
                if reference["split"] != split:
                    raise ValueError(f"{row['id']} does not belong to {split}")
                fit, truth = view_examples(row, split, reference, visible)
                write_line(out, fit)
                write_line(scorer, truth)
                counts[f"{split}_views"] += 1
                counts[f"{split}_eligible"] += fit["eligible"]
                counts[f"{split}_wrong_track"] += bool(truth["wrong_frames"])
    report = dict(shots_by_split=Counter(s["split"] for s in shots.values()),
                  views=counts, spin_audit=spin_audit(reports))
    (args.output / "export-report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shots", type=Path, required=True, help="Frozen shots.jsonl")
    parser.add_argument("--samples", type=Path, nargs="+", required=True, help="Original AD sample manifests")
    parser.add_argument("--dump", type=Path, nargs="+", required=True, help="Frozen validation/test JSONL dumps")
    export(parser.parse_args(argv))


if __name__ == "__main__":
    main()
