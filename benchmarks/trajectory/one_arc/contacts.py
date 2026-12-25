"""Locate players at proxy shared contacts. Only the time comes from stereo."""
import json
from pathlib import Path

import cv2
import numpy as np

from ..caltennis.sessions import video
from ..caltennis.geometry import rays


def pairs(refs):
    rows = sorted(refs.values(), key=lambda r: (r["day"], r["west_start_s"]))
    for a, b in zip(rows, rows[1:]):
        dt = b["west_start_s"] - a["west_start_s"]
        if (a["day"], a["window"]) != (b["day"], b["window"]) or dt > 2.7:
            continue
        lines = []
        for r, offset, tail in [(a, 0., True), (b, dt, False)]:
            t = np.array(r["time_s"])
            mask = (t >= t[-1]-.25) if tail else (t <= t[0]+.25)
            if "bounce_s" in r:
                mask &= (t > r["bounce_s"]) if tail else (t < r["bounce_s"])
            if mask.sum() < 4:
                break
            lines.append(np.polyfit(t[mask]+offset, np.array(r["xyz_m"])[mask, 0], 1))
        if len(lines) != 2:
            continue
        m, c = lines[0]-lines[1]
        if lines[0][0]*lines[1][0] >= 0 or abs(m) < 10:
            continue
        hit = -c/m
        if a["time_s"][-1]-.02 <= hit <= dt+b["time_s"][0]+.02:
            yield a, b, hit, hit-dt


def feet(result, camera, grounded=False):
    origin = np.array(camera["position_m"])
    for box, joints in zip(result.boxes.xyxy.cpu().numpy(), result.keypoints.data.cpu().numpy()):
        l, top, r, bottom = box
        if bottom >= camera["image_size_px"][1]-10:
            continue
        reliable = min(joints[15:17, 2]) > .5
        if grounded and (not reliable or min(l, top, camera["image_size_px"][0]-r) <= 10):
            continue
        pixel = joints[15:17, :2].mean(0) if reliable else [(l+r)/2, bottom]
        ray, = rays(camera, np.array([pixel]))
        if ray[2] >= -1e-4:
            continue
        x, y, _ = origin + ray*((.09 if reliable else 0)-origin[2])/ray[2]
        if -5 < x < 28.77 and -1.5 < y < 12.47:
            yield [x, y]


def extract(root, dataset, weights):
    from ultralytics import YOLO
    model = YOLO(weights)
    audit = json.loads((root/"audit.json").read_text())
    records = {}
    for split in ["validation", "test"]:
        refs = json.loads((root/f"{split}-reference.json").read_text())
        for a, b, end, start in pairs(refs):
            day = a["day"]
            for j, side in enumerate("WE"):
                info = audit[day]
                t = a["west_start_s"]+end
                if j:
                    t = info["clock"]["offset_s"] + (1+info["clock"]["drift"])*t
                cap = cv2.VideoCapture(str(video(dataset, day, side)))
                cap.set(cv2.CAP_PROP_POS_MSEC, 1000*t)
                ok, frame = cap.read()
                cap.release()
                if not ok:
                    raise ValueError((day, side, t))
                camera = info["cameras"][j]
                assert list(frame.shape[1::-1]) == camera["image_size_px"]
                result, = model(frame, imgsz=1280, device=0, verbose=False)
                records[a["id"]+"-"+side] = dict(next=b["id"]+"-"+side, end=end,
                    start=start, players=list(feet(result, camera)))
    Path("contacts.json").write_text(json.dumps(records))
    print(len(records), "shared views")


if __name__ == "__main__":
    import sys
    extract(*map(Path, sys.argv[1:]))
