"""Build frame-clock queries and attach event supervision to frozen WASB tracks."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from score import index, read_rows

KINDS = ("hit", "bounce", "net")
WASB_REVISION = "923462cacdeb3353b84ddebdedb3f4b7a8553b0f"
WASB_WEIGHTS = "9d391239ab10c733f8e5bfadf16ab72838e7a8ebc88e8ae2038501c03d42b4bb"


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def measured(track):
    times = track["timestamps_s"]
    if len(times) != track["frame_count"] or not times or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("Invalid video clock")
    return [
        dict(time_s=times[d["frame"]], pixel=[d["x_px"], d["y_px"]])
        for d in track["ball_track"] if d["provenance"] == "measured"
    ]


def frozen(inputs, pilot, review):
    names = read_json(review)
    rows = index(read_rows(inputs))
    if rows.keys() != names.keys():
        raise ValueError("Frozen track and full-review clip inventories differ")
    for key, row in rows.items():
        meta = names[key]
        track_path = pilot / key / "track.json"
        track = read_json(track_path)
        provenance = read_json(pilot / key / "provenance.json")
        if not meta["video_sha256"] == track["video_sha256"] == provenance["clip_sha256"]:
            raise ValueError(f"Review and WASB track do not belong to the same video for {key}")
        if row["samples"] != measured(track):
            raise ValueError(f"WASB samples differ from the frozen inputs for {key}")
        times = track["timestamps_s"]
        a, b = meta["frames"]
        events = [dict(kind="hit", time_s=times[i]) for i in meta["hit_frames"]]
        events += [dict(kind=e["kind"], time_s=times[e["frame"]])
                   for e in meta["events"] if e["kind"] != "hit"]
        def after(i):
            return times[i + 1] if i + 1 < len(times) else times[i] + (times[i] - times[i - 1])

        yield dict(row, frame_times_s=times, events=sorted(events, key=lambda e: e["time_s"]),
                   coverage_s={kind: [[times[a], times[b]]] for kind in KINDS},
                   downtime_s=[[times[a], after(b)] for a, b in meta["downtime_frames"]],
                   recording=provenance["source_sha256"], video_sha256=track["video_sha256"])


def ranges(known, times):
    result = []
    start = None
    for i, valid in enumerate([*known, False]):
        if valid and start is None:
            start = i
        if not valid and start is not None:
            result.append([times[start], times[i - 1]])
            start = None
    return result


def camera_from_track(track, report, key):
    camera = report["camera"]
    dims = ["width", "height", "frame_count", "video_sha256"]
    if camera is None or any(camera.get("distortion") or []) or any(report[k] != track[k] for k in dims):
        raise ValueError(f"{key}: need a matching full pinhole camera")
    source = track["source"]
    if (source["stride"] != 1 or source["upstream_revision"] != WASB_REVISION
            or source["weights_sha256"] != WASB_WEIGHTS):
        raise ValueError(f"{key}: expected the frozen WASB Tennis stride-1 detector")
    k = camera["K"]
    r, t = camera["R"], camera["t"]
    return dict(position_m=[-sum(r[j][i] * t[j] for j in range(3)) for i in range(3)],
                world_to_camera=r, image_size_px=[track["width"], track["height"]],
                focal_px=[k[0][0], k[1][1]], principal_px=[k[0][2], k[1][2]])


def from_wasb(track_path, calibration, key, review, recording):
    track = read_json(track_path)
    times = track["timestamps_s"]
    row = dict(id=key, camera=camera_from_track(track, read_json(calibration), key),
               video_sha256=track["video_sha256"], frame_times_s=times, samples=measured(track))
    if review:
        labels = read_json(review)
        if not recording or labels["video_sha256"] != track["video_sha256"]:
            raise ValueError("Labeled video must match the WASB sidecar and name its recording group")
        coverage = labels["coverage_frames"]
        if any(k not in KINDS or any(not 0 <= a <= b < len(times) for a, b in spans)
               for k, spans in coverage.items()):
            raise ValueError("Invalid event review coverage")
        events = []
        for event in labels["events"]:
            kind, frame = event["kind"], event["frame"]
            if kind not in KINDS or not 0 <= frame < len(times):
                raise ValueError("Invalid event frame")
            mark = dict(kind=kind, time_s=times[frame])
            if "uncertain_s" in event:
                mark["uncertain_s"] = event["uncertain_s"]
            events.append(mark)
        row.update(recording=recording, events=events,
                   coverage_s={k: [[times[a], times[b]] for a, b in spans]
                               for k, spans in coverage.items()})
    return row


def broadcast(root, cameras, games):
    """TrackNet broadcast event statuses on matching stride-1 WASB observations."""
    for cal in sorted(cameras.glob("*.json")):
        key = cal.stem
        game = key.split("-")[0]
        if game not in games:
            continue
        track = read_json(root / "wasb" / f"{key}.json")
        camera = camera_from_track(track, read_json(cal), key)
        times = track["timestamps_s"]
        labels = root / "clips" / f"{key}.labels.csv"
        rgb = root / "clips" / f"{key}.mkv"
        if sha256(rgb) != track["video_sha256"]:
            raise ValueError(f"{key}: cached WASB observations refer to a different MKV")
        status = [""] * len(times)
        seen = set()
        with labels.open(newline="") as stream:
            for row in csv.DictReader(stream):
                frame = int(Path(row["file name"].strip()).stem)
                if frame in seen or not 0 <= frame < len(times):
                    raise ValueError(f"{key}: duplicate or out-of-range label frame {frame}")
                seen.add(frame)
                status[frame] = row["status"].strip()
        coverage = ranges([s in {"0", "1", "2"} for s in status], times)
        events = [dict(time_s=times[i], kind={"1": "hit", "2": "bounce"}[s])
                  for i, s in enumerate(status) if s in {"1", "2"}]
        yield dict(id=key, recording=game, video_sha256=track["video_sha256"], camera=camera,
                   frame_times_s=times, samples=measured(track), events=events,
                   coverage_s=dict(hit=coverage, bounce=coverage))


def write_rows(path, rows):
    with path.open("x") as out:
        count = 0
        for row in rows:
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=out)
            count += 1
    if not count:
        path.unlink()
        raise ValueError("No rows selected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pilot_args = commands.add_parser("frozen")
    pilot_args.add_argument("inputs", type=Path)
    pilot_args.add_argument("pilot", type=Path)
    pilot_args.add_argument("review", type=Path)
    pilot_args.add_argument("output", type=Path)
    real_args = commands.add_parser("broadcast")
    real_args.add_argument("cache", type=Path)
    real_args.add_argument("cameras", type=Path)
    real_args.add_argument("output", type=Path)
    real_args.add_argument("--games", nargs="+", required=True)
    wasb_args = commands.add_parser("wasb")
    wasb_args.add_argument("track", type=Path)
    wasb_args.add_argument("calibration", type=Path)
    wasb_args.add_argument("id")
    wasb_args.add_argument("output", type=Path)
    wasb_args.add_argument("--review", type=Path)
    wasb_args.add_argument("--recording")
    args = parser.parse_args()
    if args.command == "frozen":
        rows = frozen(args.inputs, args.pilot, args.review)
    elif args.command == "broadcast":
        rows = broadcast(args.cache, args.cameras, set(args.games))
    else:
        rows = [from_wasb(args.track, args.calibration, args.id, args.review, args.recording)]
    write_rows(args.output, rows)
