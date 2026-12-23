"""Local visual check of frozen additions using existing preview clocks."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np


def sheet(rows):
    tiles = []
    for k, t in rows:
        root = {
            "u": "rally-unseen-dec18",
            "b": "rally-independent-01",
            "c": "rally-independent-02/review",
            "d": "rally-independent-03",
            "e": "rally-independent-04",
        }
        video = Path("outputs") / root[k[0]] / "preview" / (k + ".mp4")
        meta = json.loads(video.with_suffix(".json").read_bytes())
        data = json.loads(
            (
                Path("outputs/rally-independent-04/continuity/data") / (k + ".json")
            ).read_bytes()
        )
        track = data["views"]["base"][0]
        assert (
            meta["video_sha256"] == track["video_sha256"]
            and meta["times"] == track["frame_times_s"]
        )
        cap = cv2.VideoCapture(str(video))
        parts = []
        for dt in (-0.20, 0.0, 0.25, 0.60, 0.95):
            i = abs(np.array(meta["times"]) - t - dt).argmin()
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            assert ok
            part = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            cv2.putText(
                part,
                f"{k} {meta['times'][i]:.2f}",
                (4, 16),
                0,
                0.48,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            parts.append(part)
        cap.release()
        tiles.append(np.hstack(parts))
    return np.vstack(tiles)


if __name__ == "__main__":
    rows = [
        (r["k"], r["t"]) for r in json.loads(Path(sys.argv[1]).read_bytes())["extra"]
    ]
    for i in range(0, len(rows), 4):
        cv2.imwrite(f"{sys.argv[2]}-{i}.jpg", sheet(rows[i : i + 4]))
