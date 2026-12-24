"""Render the flat v1 edit from a scored hand_toss export and its source MP4."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from trim_hits import select, windows

FPS = 30
HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 788
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: HUD,DejaVu Sans,24,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,0,0,4,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def stamp(t):
    cs = round(t * 100)
    return f"{cs//360000}:{cs//6000%60:02}:{cs//100%60:02}.{cs%100:02}"


def overlay(name, spans, peaks, threshold):
    lines = [HEADER]
    mint, amber, muted = "B9F765", "70C5FF", "C8B8AA"

    def label(a, b, x, text, color="FFFFFF", size=24):
        style = rf"{{\pos({x},34)\c&H{color}&\fs{size}}}"
        lines.append(f"Dialogue: 0,{stamp(a)},{stamp(b)},HUD,,0,0,0,,{style}{text}\n")

    previous = 0
    for i, (a, b) in enumerate(spans, 1):
        label(a, b, 20, name.upper(), mint, 28)
        label(a, b, 105, "SOURCE", muted, 17)
        label(a, b, 385, f"CLIP  {i:02} / {len(spans):02}", size=22)
        if a > previous:
            label(a, b, 586, f"SKIPPED  {a-previous:.1f}s", muted, 21)
        previous = b
        for tick in range(round(a*10), round(b*10)+1):
            t = tick / 10
            start, end = max(a, t-.05), min(b, t+.05)
            if start < end:
                label(start, end, 196, f"{tick//600:02}:{tick//10%60:02}.{tick%10}", size=27)
        events = [(t, p) for t, p in peaks if a <= t < b]
        for j, (t, p) in enumerate(events):
            end = min(b, t+.55, events[j+1][0] if j+1 < len(events) else b)
            strong = p >= threshold
            label(t, end, 950, "HIT" if strong else "TRIM PEAK", mint if strong else amber)
            label(t, end, 1138, f"{p:.3f}", size=27)
    return "".join(lines)


def render(video, scores, output):
    row = json.loads(scores.read_text())
    sha = hashlib.sha256()
    with video.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
    if sha.hexdigest() != row["video_sha256"]:
        raise ValueError("Scores do not match the input video")
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(video)
    ]))["streams"]
    duration = float(next(s for s in streams if s["codec_type"] == "video")["duration"])
    audio = any(s["codec_type"] == "audio" for s in streams)
    spans = windows(select(row, .40), duration, 2, 2.2, 2.5)
    peaks = sorted((t, p) for t, p in row["hit_peaks"] if p >= .4)
    # Quantize both streams on one frame grid. At 48 kHz, 1600 samples = 1 frame.
    cuts = [(round(a*FPS), round(b*FPS)) for a, b in spans]
    expr = "+".join(f"between(n,{a},{b-1})" for a, b in cuts)
    with tempfile.TemporaryDirectory() as temp:
        ass = Path(temp) / "review.ass"
        ass.write_text(overlay(scores.stem, [(a/FPS, b/FPS) for a,b in cuts],
                               peaks, row["threshold"]))
        vf = (f"fps={FPS},select='{expr}',scale=1280:720,setsar=1,"
              f"pad=1280:788:0:68:0x101D2A,ass={ass},setpts=N")
        cmd = ["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-n", "-threads", "4",
               "-i", str(video), "-map", "0:v:0", "-filter_threads", "4", "-vf", vf]
        if audio:
            cmd += ["-map", "0:a:0", "-af",
                    f"aresample=48000:async=1:first_pts=0,asetnsamples=n=1600,"
                    f"aselect='{expr}',asetpts=N/SR/TB", "-c:a", "aac", "-b:a", "128k"]
        subprocess.run(cmd + ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                              "-pix_fmt", "yuv420p", "-threads", "6",
                              "-movflags", "+faststart", str(output)], check=True)
    print(json.dumps(dict(duration_s=duration, keep_s=spans, frames=sum(b-a for a,b in cuts),
                          peaks=len(peaks), hits=len(row["hits_s"]), audio=audio)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("video", "scores", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    render(args.video, args.scores, args.output)
