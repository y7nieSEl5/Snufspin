import cv2
import numpy as np


def paint(image, seed):
    a, b = np.reshape(seed, (2, 2))
    dx, dy = b - a
    n = np.array([-dy, dx]) / np.hypot(dx, dy)
    step = np.arange(-12, 13)
    grid = np.linspace(a, b, 104)[2:-2, None] + step[None, :, None] * n
    gray = cv2.remap(image, grid.astype("float32"), None, cv2.INTER_LINEAR).astype(float)
    bright = gray - np.median(gray, axis=1)[:, None]
    peak = bright.argmax(1)
    strength = bright.max(1)
    mask = (strength > 22) & (abs(step[peak]) <= 7)
    weights = np.maximum(0, bright - 0.25 * strength[:, None]) * (abs(step - step[peak, None]) <= 5)
    return (grid[mask] * weights[mask, :, None]).sum(1) / weights[mask].sum(1)[:, None]
