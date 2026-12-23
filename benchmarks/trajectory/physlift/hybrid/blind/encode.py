"""Encode precommitted windows without consulting detector output."""

import hashlib
import json
import shutil
import subprocess
import sys
from itertools import pairwise
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def frames(path):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "frame=best_effort_timestamp_time",
        "-of",
        "json",
        str(path),
    ]
    return [
        float(f["best_effort_timestamp_time"])
        for f in json.loads(subprocess.check_output(cmd))["frames"]
    ]


def convert(args, dest, width, height, quality):
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-threads",
            "4",
            *args,
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-vf",
            f"scale={width}:{height},setsar=1",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(quality),
            "-threads",
            "4",
            "-bf",
            "0",
            "-g",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-fps_mode",
            "passthrough",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(dest),
        ],
        check=True,
    )


if __name__ == "__main__":
    key = sys.argv[1]
    root = Path(sys.argv[2])
    item = json.loads(Path("plan.json").read_text())[key]
    src = root / item["video"]
    assert digest(src) == item["sha256"]
    folder = Path("raw") / key
    folder.mkdir(exist_ok=True, parents=True)
    cal = root / item["calibration"]
    if "calibration_sha256" in item:
        assert digest(cal) == item["calibration_sha256"]
    else:
        assert json.loads(cal.read_text())["annotation_file"] == item["video"]
    shutil.copyfile(cal, folder / "cal.json")
    video = folder / "clip.mp4"
    proxy = Path("preview") / (key + ".mp4")
    proxy.parent.mkdir(exist_ok=True)
    convert(
        [
            "-ss",
            str(item["start_s"]),
            "-i",
            str(src),
            "-t",
            str(item["end_s"] - item["start_s"]),
        ],
        video,
        1920,
        1088,
        17,
    )
    convert(["-i", str(video)], proxy, 1280, 726, 19)
    t = frames(video)
    p = frames(proxy)
    assert len(t) == len(p) and max(abs(a - b) for a, b in zip(t, p)) < 0.0001
    assert t[0] == 0 and abs(t[-1] - 75) < 0.1 and all(a < b for a, b in pairwise(t))
    has_audio = bool(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=index",
                "-of",
                "csv=p=0",
                str(proxy),
            ]
        ).strip()
    )
    meta = {
        "audio": has_audio,
        "id": key,
        "source_sha256": item["sha256"],
        "video_sha256": digest(video),
        "proxy_sha256": digest(proxy),
        "times": t,
    }
    for path in (folder / "info.json", proxy.with_suffix(".json")):
        path.write_text(json.dumps(meta))
