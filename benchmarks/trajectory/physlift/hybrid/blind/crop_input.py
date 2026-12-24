"""Respect the frozen camera gate when it declines a distant-court crop."""

import json
import sys
from pathlib import Path

from far_wasb import capture

folder, upstream = map(Path, sys.argv[1:])
key = folder.name
report = json.loads((folder / f"{key}-30.jsonl").read_text())
dest = folder / "zoom.json"
if report["distant_crop"] is None:
    track = json.loads((folder / "contact.jsonl").read_text())
    assert track["video_sha256"] == report["video_sha256"]
    data = {
        "video_sha256": track["video_sha256"],
        "crop": None,
        "blobs": [[] for _ in track["frame_times_s"]],
    }
    with dest.open("x") as stream:
        json.dump(data, stream)
else:
    capture(folder / "clip.mp4", report, upstream, dest)
