"""Prepare a read-only review of video-aligned player tracks."""

from hashlib import sha256
import json
from math import dist
from pathlib import Path
import re

from snufspin.court import LANDMARKS, LENGTH, LINES
from snufspin.video import probe_video


def digest(path):
    result = sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            result.update(data)
    return result.hexdigest()


def continuity(report):
    """Screen candidate jumps for review. These are not verified tracking errors."""
    times = report["timestamps_s"]
    tracks, events = [], []

    def center(p):
        l, t, r, b = p["box_xyxy_px"]
        return (l + r) / 2, (t + b) / 2

    for side in ("near", "far"):
        for rows in zip(*(f[side] for f in report["frames"])):
            visible = [(i, p) for i, p in enumerate(rows) if p["visible"]]
            label = rows[0]["track_id"]
            stats = dict(track_id=label, visible=len(visible), total=len(rows), close_steps=0,
                         depth_flags=0, image_flags=0, hip_frames=0)
            stats["hip_frames"] = sum(p["position_source"] == "hips" for _, p in visible)
            for (i, a), (j, b) in zip(visible, visible[1:]):
                dt = times[j] - times[i]
                if dt <= .10:
                    stats["close_steps"] += 1
                    dx = abs(a["x_m"] - b["x_m"])
                    if dx >= .75:
                        stats["depth_flags"] += 1
                        events.append((dx / .75, j, label, f"Depth changed {dx:.1f} m",
                                       f"{a['position_source']} → {b['position_source']}"))
                if dt <= .25:
                    height = max(p["box_xyxy_px"][3] - p["box_xyxy_px"][1] for p in (a, b))
                    motion = dist(center(a), center(b)) / height
                    if motion >= .60:
                        stats["image_flags"] += 1
                        events.append((motion / .60, j, label, f"Box moved {motion:.1f}× its height",
                                       f"{dt * 1000:.0f} ms between observations"))
            tracks.append(stats)
    choices = []
    for _, j, label, title, detail in sorted(events, reverse=True):
        if any(abs(times[j] - times[q["frame"]]) < .5 for q in choices):
            continue
        choices.append(dict(frame=j, track_id=label, title=title, detail=detail))
        if len(choices) == 8:
            break
    return dict(tracks=tracks, flags=sorted(choices, key=lambda row: row["frame"]))


def prepare_player_session(manifest):
    clips, videos, tracks = {}, {}, {}
    for name, entry in json.loads(manifest.read_text()).items():
        if not re.fullmatch(r"[a-z0-9-]+", name):
            raise ValueError(f"invalid clip ID {name!r}")

        def path(key):
            return (manifest.parent / entry[key]).resolve(strict=True)

        src = path("video")
        playback = path("playback") if "playback" in entry else src
        calibration = path("calibration")
        data = path("players").read_bytes()
        report = json.loads(data)
        if (report["schema_version"] not in (1, 2) or report["video_sha256"] != digest(src)
                or report["calibration_sha256"] != digest(calibration)):
            raise ValueError(f"player track does not match the video and calibration for {name}")
        if playback != src and digest(playback) != entry.get("playback_sha256"):
            raise ValueError(f"playback copy hash does not match for {name}")
        video = probe_video(playback)
        times = report["timestamps_s"]
        if ((video.width, video.height) != (report["width"], report["height"])
                or len(times) != len(video.timestamps_s) or len(times) != len(report["frames"])
                or any(abs(a - b) > .0001 for a, b in zip(times, video.timestamps_s))
                or any(i != f["frame"] for i, f in enumerate(report["frames"]))):
            raise ValueError(f"player track differs from playback frame metadata for {name}")
        clips[name] = dict(title=entry["title"], detail=entry.get("detail", ""),
                           first_pts_s=video.first_pts_s, **continuity(report))
        videos[name] = playback
        tracks[name] = data
    if not clips:
        raise ValueError("player review needs at least one clip")
    lines = [[LANDMARKS[a][:2], LANDMARKS[b][:2]] for a, b in LINES.values()]
    return dict(clips=clips, lines=lines, net_x=LENGTH / 2), videos, tracks
