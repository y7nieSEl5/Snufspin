"""Detect small yellow-green or bright transients at native resolution."""

import cv2
import numpy as np


def response(image):
    b, g, r = cv2.split(image.astype(np.float32))
    yellow = np.minimum(g, r) - b
    return g + 0.65 * np.clip(yellow, -50, 100) + 0.3 * np.clip(g - r, -60, 60)


def peaks(images):
    before, now, after = map(response, images)
    # Positive evidence must survive on both sides of the current image.
    # Suppress solid moving areas by requiring a compact spatial maximum.
    change = now - np.maximum(before, after)
    score = cv2.GaussianBlur(change, (5, 5), 1.0)
    contrast = now - cv2.boxFilter(now, -1, (19, 19))
    score = np.minimum(score, cv2.GaussianBlur(contrast, (5, 5), 1.0))
    y, x = np.where(
        (score > 10) & (score == cv2.dilate(score, np.ones((15, 15), np.uint8)))
    )
    order = np.argsort(-score[y, x], kind="stable")[:32]
    return [
        [int(x[j]), int(y[j]), min(1.0, float(score[y[j], x[j]]) / 100)] for j in order
    ]
