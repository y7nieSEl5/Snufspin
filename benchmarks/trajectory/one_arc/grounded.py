"""YOLO ankle medians at the frozen stereo proxy contacts."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .contacts import feet, pairs, video


def extract(root, dataset, weights):
    from ultralytics import YOLO
    model = YOLO(weights)
    audit = json.loads((root/"audit.json").read_text())
    refs = json.loads((root/"test-reference.json").read_text())
    records = {}
    for a, b, end, start in pairs(refs):
        if "bounce_s" in a and "bounce_s" in b:
            continue
        day = a["day"]
        info = audit[day]
        for j, side in enumerate("WE"):
            t = a["west_start_s"] + end
            if j:
                t = info["clock"]["offset_s"] + (1+info["clock"]["drift"])*t
            cap = cv2.VideoCapture(str(video(dataset, day, side)))
            cap.set(cv2.CAP_PROP_POS_MSEC, 1000*(t-.085))
            frames = []
            while True:
                ok, frame = cap.read()
                pts = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                if not ok or pts > t+.08:
                    break
                if abs(pts-t) <= .08:
                    frames.append(frame)
            cap.release()
            camera = info["cameras"][j]
            assert frames and list(frames[0].shape[1::-1]) == camera["image_size_px"]
            poses = model(frames, imgsz=1280, device=0, verbose=False)
            points = [list(feet(p, camera, grounded=True)) for p in poses]
            players = []
            for near in (True, False):
                tracks = [[xy for xy in frame if (xy[0] < 11.885) == near] for frame in points]
                xy = [row[0] for row in tracks if len(row) == 1]
                if len(xy) >= 2 and np.max(np.ptp(xy, axis=0)) < 1.5:
                    players.append(np.median(xy, axis=0).tolist())
            records[a["id"]+"-"+side] = dict(next=b["id"]+"-"+side, end=end,
                                               start=start, players=players)
    Path("grounded.json").write_text(json.dumps(records))


if __name__ == "__main__":
    extract(*map(Path, sys.argv[1:]))
