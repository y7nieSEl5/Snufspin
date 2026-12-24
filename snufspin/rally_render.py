"""Render v1 edits while evaluating the rally overlay on source timestamps."""
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from .rally_overlay import RallyOverlay

FPS = 30


def schedule(clock, keep):
    cuts = [(round(a*FPS), round(b*FPS)) for a, b in keep]
    target = np.array([i/FPS for a, b in cuts for i in range(a, b)])
    t = np.asarray(clock)
    j = np.clip(t.searchsorted(target), 1, len(t)-1)
    j -= target - t[j-1] < t[j] - target
    return cuts, j


def render(source, clock, keep, hits, shots, physics, output):
    cv2.setNumThreads(2)
    cuts, indices = schedule(clock, keep)
    overlay = RallyOverlay(hits, shots, physics, FPS)
    audio = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0",
                                     "-show_entries", "stream=index", "-of", "csv=p=0", source])
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "replay.mp4"
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", "1600x900", "-r", str(FPS), "-i", "-", "-map", "0:v:0"]
        if audio.strip():
            expr = "+".join(f"between(n,{a},{b-1})" for a, b in cuts)
            cmd = cmd[:-2] + ["-i", str(source), "-map", "0:v:0", "-map", "1:a:0",
                              "-af", f"aresample=48000:async=1:first_pts=0,asetnsamples=n=1600,"
                              f"aselect='{expr}',asetpts=N/SR/TB", "-c:a", "aac", "-b:a", "128k"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "veryfast",
                "-threads", "6", "-movflags", "+faststart", str(staged)]
        cap = cv2.VideoCapture(str(source))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        try:
            current = -1
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
                for index in indices:
                    while current < index:
                        if not cap.grab():
                            raise ValueError(f"Source ended before frame {index}")
                        current += 1
                    ok, image = cap.retrieve()
                    if not ok or image.shape != (1088, 1920, 3):
                        raise ValueError("Expected the scored 1920x1088 recording")
                    overlay.draw(image, clock[index])
                    frame = cv2.resize(image, (1600, 900), interpolation=cv2.INTER_AREA)
                    proc.stdin.write(memoryview(frame))
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("Replay encoding failed")
        finally:
            cap.release()
        staged.replace(output)
