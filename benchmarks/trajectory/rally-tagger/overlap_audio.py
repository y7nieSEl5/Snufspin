"""Check nominal CalTennis wall clocks by aligning audio onset envelopes."""

import json
import subprocess

import numpy as np
from scipy.signal import correlate

from fresh_batch import ROOT, SOURCES


def envelope(source):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "2",
        "-i",
        str(ROOT / source["video"]),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "8000",
        "-f",
        "s16le",
        "-",
    ]
    raw = np.frombuffer(subprocess.check_output(cmd), dtype="<i2")
    x = raw[: len(raw) // 40 * 40].astype(np.float32).reshape(-1, 40)
    power = np.mean(np.diff(x, axis=1) ** 2, axis=1)
    log = np.log1p(power)
    return np.maximum(0, log[2:] - log[:-2])


def match(a, b, offset, step=200):
    """Search full timeline for a minute from b, including a second-best control."""
    u = b[offset * step : (offset + 60) * step]
    if len(u) < step * 20 or np.std(u) < 1e-5:
        raise ValueError("Insufficient audio")
    u = u - u.mean()
    x = a.astype(np.float64)

    def sums(y):
        total = np.cumsum(np.r_[0.0, y])
        return total[len(u) :] - total[: -len(u)]

    scale = np.sqrt(np.maximum(1e-6, sums(x * x) - sums(x) ** 2 / len(u)))
    score = correlate(x, u, mode="valid", method="fft") / scale / np.linalg.norm(u)
    j = int(np.argmax(score))
    best = score[j]
    score[max(0, j - step) : j + step] = -1.0
    return [j / step - offset, round(float(best), 4), round(float(score.max()), 4)]


if __name__ == "__main__":
    primary = SOURCES[83]
    assert primary["session"] == "10_16_2025_16_00_court5"
    a = envelope(primary)
    for i in (84, 85, 86, 87):
        source = SOURCES[i]
        if source["session"] != primary["session"]:
            raise ValueError("Unexpected partner")
        b = envelope(source)
        print(
            json.dumps(
                [i, len(b) / 200, [match(a, b, k) for k in range(0, int(len(b) / 200) - 20, 360)]]
            ),
            flush=True,
        )
