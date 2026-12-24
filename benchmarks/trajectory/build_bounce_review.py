"""Package frame-accurate local CalTennis footage for the inline bounce reviewer."""

import argparse
import base64
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from .run_pilot import HERE, PILOT, read_json

GEOMETRY = {"width": 320, "topHeight": 182, "detailHeight": 144, "fps": 30,
            "sourceWidth": 1920, "sourceHeight": 1088, "cropWidth": 192, "cropHeight": 100}
MAX_WIDGET_BYTES = 1_000_000
LABELS = {"mar4": "Mar 4 SW", "mar9": "Mar 9 SW", "oct2": "Oct 2 N"}


def clip_frames(capture, track, flight, first, last):
    shape = GEOMETRY
    review_frames = []
    positions = []
    anchors = [*flight["manual_centers"], [flight["bounce_frame"], *flight["bounce_guess_px"]]]
    anchors.sort(key=lambda row: row[0])
    a_frame, a_x, a_y = np.array(anchors).T
    capture.set(cv2.CAP_PROP_POS_FRAMES, first)
    for frame in range(first, last + 1):
        ok, source = capture.read()
        if not ok or source.shape[:2] != (shape["sourceHeight"], shape["sourceWidth"]):
            raise ValueError(f"could not decode pilot frame {frame}")
        measured = track.get(frame)
        x, y = (measured["x_px"], measured["y_px"]) if measured else (None, None)
        cx, cy = np.interp(frame, a_frame, a_x), np.interp(frame, a_frame, a_y)
        if (frame > flight["bounce_frame"] and measured is not None
                and abs(x - cx) < 230 and abs(y - cy) < 110):
            cx, cy = x, y
        crop_width, crop_height = shape["cropWidth"], shape["cropHeight"]
        # Keep nearby frames on a common crop grid so the fixed background compresses well.
        left = int(np.clip(48 * round((cx - crop_width / 2) / 48), 0, shape["sourceWidth"] - crop_width))
        top = int(np.clip(28 * round((cy - crop_height / 2) / 28), 0, shape["sourceHeight"] - crop_height))
        overview = cv2.resize(source, (192, 108), interpolation=cv2.INTER_AREA)
        overview = cv2.resize(overview, (shape["width"], shape["topHeight"]), interpolation=cv2.INTER_LINEAR)
        crop = source[top:top + crop_height, left:left + crop_width]
        detail = cv2.resize(crop, (shape["width"], shape["detailHeight"]), interpolation=cv2.INTER_LINEAR)
        review_frames.append(np.vstack((overview, detail)).tobytes())
        positions.append([left, top, round(x, 1) if measured else None, round(y, 1) if measured else None])
    return b"".join(review_frames), positions


def encode(proxy_path, frames, crf):
    width = GEOMETRY["width"]
    height = GEOMETRY["topHeight"] + GEOMETRY["detailHeight"]
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", str(GEOMETRY["fps"]), "-i", "-", "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "slow", "-crf", str(crf),
        "-threads", "2", "-g", "24", "-movflags", "+faststart", str(proxy_path),
    ], input=frames, check=True)
    return base64.b64encode(proxy_path.read_bytes()).decode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--crf", type=int, default=32)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    manifests = read_json(HERE / "pilot-flights.json")
    entries = []
    with tempfile.TemporaryDirectory(prefix="snufspin-review-") as temporary:
        for slug, manifest in manifests.items():
            clip = PILOT / slug
            report = read_json(clip / "track.json")
            capture = cv2.VideoCapture(str(clip / "clean.mp4"))
            capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
            track = {point["frame"]: point for point in report["ball_track"]}
            try:
                for flight in manifest["flights"]:
                    contact, bounce = flight["contact_frame"], flight["bounce_frame"]
                    first, last = max(0, contact - 3), min(bounce + 10, report["frame_count"] - 1)
                    data, frame_data = clip_frames(capture, track, flight, first, last)
                    for index, frame in enumerate(range(first, last + 1)):
                        frame_data[index].append(report["timestamps_s"][frame])
                    media = encode(Path(temporary) / "frames.mp4", data, args.crf)
                    entries.append({
                        "id": flight["id"], "label": f"{LABELS[slug]} · flight {flight['id'].split('-')[-1]}",
                        "first": first, "last": last, "contact": contact, "bounce": bounce,
                        "guess": flight["bounce_guess_px"], "frames": frame_data, "media": media,
                    })
                    print(f"{flight['id']}: {last - first + 1} frames, {len(media)} encoded bytes", flush=True)
            finally:
                capture.release()
    data = json.dumps({"flights": entries, "geometry": GEOMETRY}, separators=(",", ":"), allow_nan=False)
    fragment = (HERE / "bounce-review.html").read_text(encoding="utf-8").replace("__PILOT_MEDIA__", data)
    size = len(fragment.encode("utf-8"))
    if size > MAX_WIDGET_BYTES:
        raise ValueError(f"review fragment is {size:,} bytes, above the 1 MB limit. Increase --crf.")
    args.output.write_text(fragment, encoding="utf-8")
    print(f"Wrote {size:,} bytes to {args.output}")


if __name__ == "__main__":
    main()
