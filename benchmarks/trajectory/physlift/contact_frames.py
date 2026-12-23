"""Extract before/at/after frame evidence for private review on sc4."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from lens import Lens

from contact_trace import read, stages


def inspect(key, cases, video, output):
    data = read(f"rally-independent-04/continuity/data/{key}.json")
    track = data["views"]["base"][0]
    size = track["camera"]["image_size_px"]
    times = np.array(track["frame_times_s"])
    cal = stages(key)[1] / "cal.json"
    lens = Lens.from_calibration(read(cal), size) if cal.exists() else None
    cap = cv2.VideoCapture(str(video))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(times), key
    for r in cases:
        t = r["t"]
        frames = []
        for dt in (-0.12, 0, 0.12):
            i = int(np.argmin(abs(times - t - dt)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            assert ok and frame.shape[:2] == tuple(size[::-1])
            if lens:
                frame = lens.image(frame)
            thumb = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
            label = f"{key.upper()}  {times[i]:.3f}s   {r['group']}"
            cv2.rectangle(thumb, (0, 0), (270, 26), (15, 18, 20), -1)
            cv2.putText(thumb, label, (8, 18), 0, 0.55, (250, 250, 250), 1, cv2.LINE_AA)
            frames.append(thumb)
        sheet = np.hstack(frames)
        assert cv2.imwrite(str(output / f"{key}-{t:.3f}.jpg"), sheet)
    cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument(
        "roots", type=Path, help="JSON mapping batch letter to parent of clip folders"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    roots = read(args.roots)
    cases = read(args.trace)
    for key in sorted({r["clip"] for r in cases}):
        inspect(
            key,
            [r for r in cases if r["clip"] == key],
            Path(roots[key[0]]).expanduser() / key / "clip.mp4",
            args.output,
        )
