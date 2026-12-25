import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from contact_audio import (
    HOP,
    RATE,
    Sync,
    decode,
    delays,
    features,
    flux,
    support,
    synchronize,
)


class AudioTests(unittest.TestCase):
    def test_silent_and_invalid(self):
        t = np.array([0.1, 0.2])
        d = np.zeros((2, 2))
        self.assertIsNone(flux(np.zeros(RATE)))
        for signal, sync in [
            (None, Sync()),
            (np.full(500, 4.0), Sync()),
            (np.zeros(500), Sync(True)),
        ]:
            self.assertFalse(features(signal, sync, t, d).any())
            self.assertTrue(
                np.isnan(support(signal, sync, t, d, np.array([0, 1]))).all()
            )

    def test_sync_and_drift(self):
        t = np.arange(1.0, 17.0)[:, None]
        x = np.zeros(9000)
        x[np.rint((t + 0.134) / HOP).astype(int)] = 4
        x = np.convolve(x, np.ones(7), mode="same")
        fit = synchronize(x, t)
        self.assertTrue(fit.valid)
        self.assertAlmostEqual(fit.lag, 0.134)
        self.assertFalse(synchronize(x, t[:4]).valid)
        x[4500:] = np.roll(x[4500:], 100)
        self.assertFalse(synchronize(x, t).valid)

    def test_sides_and_time(self):
        pose = {"timestamps_s": [0, 1], "frames": [{"near": [], "far": []}] * 2}
        camera = {"position_m": [28.77, 5.485, 1.2]}
        t = np.array([0.3, 0.6])
        delay = delays(camera, pose, t)
        np.testing.assert_allclose(delay[0] * 343, [28.77, 5.0])
        signal = np.zeros(500)
        signal[164] = 4
        sync = Sync(True, 0.01)
        hit = support(signal, sync, t, delay, np.array([1, -1]))
        self.assertAlmostEqual(hit[0], 0.328 - 0.01 - 5 / 343)
        self.assertTrue(np.isnan(hit[1]))
        self.assertEqual(features(signal, sync, t, delay)[0, 2], 1)

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg"
    )
    def test_aac_priming_delayed_stream_and_no_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            base = [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=size=32x32:duration=1",
            ]
            subprocess.run([*base, "-an", video], check=True)
            self.assertIsNone(decode(video)[0])
            x = np.zeros(RATE // 2, dtype="<f4")
            x[3200] = 0.9
            for lag in (0, 0.125):
                subprocess.run(
                    [
                        *base,
                        "-f",
                        "f32le",
                        "-ar",
                        str(RATE),
                        "-ac",
                        "1",
                        "-i",
                        "-",
                        "-af",
                        f"asetpts=PTS+{lag}/TB",
                        "-c:a",
                        "aac",
                        video,
                    ],
                    input=x.tobytes(),
                    check=True,
                )
                decoded, _ = decode(video)
                self.assertAlmostEqual(
                    np.argmax(abs(decoded)) / RATE, 0.2 + lag, delta=0.002
                )
                self.assertAlmostEqual(
                    np.argmax(flux(decoded)) * HOP, 0.2 + lag, delta=0.004
                )
