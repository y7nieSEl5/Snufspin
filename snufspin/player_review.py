"""Inspect slot identity, partial poses and estimated court positions together."""

import cv2
import numpy as np

from .court import DOUBLES_WIDTH, LANDMARKS, LENGTH, LINES
from .players import SIDES
from .video import read_sample_frames


_COLORS = {"near-1": (83, 237, 230), "near-2": (107, 162, 255),
           "far-1": (251, 211, 93), "far-2": (240, 140, 227)}
_BONES = ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
          (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
_INK = (39, 30, 19)
_WHITE = (247, 247, 239)


def _label(image, text, xy, color, size=.7):
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, cv2.LINE_AA)


def _skeleton(image, p, color, tag, labels):
    l, t, r, b = map(round, p["box_xyxy_px"])
    cv2.rectangle(image, (l, t), (r, b), color, 2, cv2.LINE_AA)
    x, y = min(l, image.shape[1] - 48), max(30, t)
    while any(abs(x - a) < 48 and abs(y - b) < 32 for a, b in labels):
        y -= 32
        if y < 30:
            y = min(b + 32, image.shape[0] - 1)
            break
    labels.append((x, y))
    cv2.rectangle(image, (x, y - 30), (x + 46, y), color, -1)
    _label(image, tag, (x + 7, y - 7), _INK)
    joints = {i: (round(u), round(v)) for i, (u, v, c) in enumerate(p["keypoints"]) if c >= .5}
    for a, b in _BONES:
        if a in joints and b in joints:
            cv2.line(image, joints[a], joints[b], color, 2, cv2.LINE_AA)
    for i in (9, 10, 15, 16):
        if i in joints:
            cv2.circle(image, joints[i], 6, _INK, -1, cv2.LINE_AA)
            cv2.circle(image, joints[i], 4, color, -1, cv2.LINE_AA)


def player_overlay(image, frame, time, camera_end):
    overlay = image.copy()
    panel = np.full((1088, 440, 3), _INK, np.uint8)
    _label(panel, "PLAYER POSITIONS", (36, 56), _WHITE, .95)
    _label(panel, f"Frame {frame['frame']}    {time:.2f} s", (36, 98), (205, 194, 164))

    def court(x, y, *_):
        sign = 1 if camera_end == "far" else -1
        return round(220 + sign * (y - DOUBLES_WIDTH / 2) * 20), round(460 + sign * (x - LENGTH / 2) * 20)

    cv2.rectangle(panel, court(-5, -2), court(LENGTH + 5, DOUBLES_WIDTH + 2), (82, 75, 33), -1)
    cv2.rectangle(panel, court(0, 0), court(LENGTH, DOUBLES_WIDTH), (123, 87, 40), -1)
    for a, b in LINES.values():
        cv2.line(panel, court(*LANDMARKS[a]), court(*LANDMARKS[b]), _WHITE, 2, cv2.LINE_AA)
    cv2.line(panel, court(LENGTH / 2, -1), court(LENGTH / 2, DOUBLES_WIDTH + 1), _INK, 5)
    labels = []
    row = 850
    for s in SIDES:
        for i, p in enumerate(frame[s]):
            color = _COLORS[p["track_id"]]
            tag = s[0].upper() + str(i + 1)
            if p.get("identity_uncertain"):
                tag = "?"
                color = (100, 195, 255)
            status = "Missing"
            if p["visible"]:
                _skeleton(overlay, p, color, tag, labels)
                x, y = court(p["x_m"], p["y_m"])
                estimated = p["position_source"] != "ankles" or p.get("identity_uncertain")
                status = f"{p['x_m']:.1f}, {p['y_m']:.1f} m"
                if p.get("identity_uncertain"):
                    status = "Identity uncertain"
                elif p["edge_clipped"]:
                    status += "  /  " + ("hips" if p["position_source"] == "hips" else "clipped")
                elif estimated:
                    status += "  /  box"
                cv2.circle(panel, (x, y), 13, _INK, -1, cv2.LINE_AA)
                cv2.circle(panel, (x, y), 10, color, 3 if estimated or p["edge_clipped"] else -1, cv2.LINE_AA)
            _label(panel, tag, (36, row), color)
            _label(panel, status, (99, row), _WHITE, .66)
            row += 48
    _label(panel, "Hollow markers excluded from stats", (36, 1060), (205, 194, 164), .55)
    height = image.shape[0]
    sidebar = cv2.resize(panel, (round(440 * height / 1088), height), interpolation=cv2.INTER_AREA)
    return np.hstack((overlay, sidebar))


def review_players(video, report, indexes, output):
    output.mkdir(parents=True, exist_ok=True)
    for i, image in read_sample_frames(video, indexes):
        overlay = player_overlay(image, report["frames"][i], video.time_at(i), report["camera_end"])
        if not cv2.imwrite(str(output / f"frame-{i:06}.jpg"), overlay):
            raise ValueError(f"could not write player overlay for frame {i}")
