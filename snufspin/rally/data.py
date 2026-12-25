import json

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def nearest(t, q):
    j = t.searchsorted(q).clip(1, len(t) - 1)
    return j - (abs(t[j - 1] - q) < abs(t[j] - q))


def labels(t, hits, bounces=None, live=None):
    y = np.full((len(t), 3), -1.0, np.float32)
    for j, events in enumerate([hits, bounces]):
        if events is not None:
            y[:, j] = 0
            for u in events:
                y[:, j] = np.maximum(y[:, j], np.exp(-0.5 * ((t - u) / 0.035) ** 2))
    if live is not None:
        y[:, 2] = live
    return y
