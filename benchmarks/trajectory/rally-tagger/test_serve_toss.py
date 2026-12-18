import unittest

import numpy as np

from serve_toss import correct


class TossTests(unittest.TestCase):
    def setUp(self):
        self.times = np.arange(181) / 60
        self.track = {
            "id": "demo",
            "frame_times_s": self.times.tolist(),
            "camera": {"principal_px": [960, 544], "focal_px": [1000, 1000]},
        }
        probs = np.zeros((len(self.times), 3))
        probs[120, 0] = 0.72
        self.signal = {
            "id": "demo",
            "frame_times_s": self.times.tolist(),
            "classes": ["hit", "bounce", "net"],
            "probabilities": probs.tolist(),
        }
        self.calls = [(1.0, 0.8)]

    def trajectory(self, *, incoming=False, strike=True, sideways=0):
        samples = []
        for t in self.times:
            u = t - 1.0
            if u < 0 and not incoming or u > 1.5:
                continue
            x = 960 + sideways * u + (1000 * max(0, u - 1) if strike else 0)
            y = 740 - 900 * u + 600 * u * u
            samples.append({"time_s": t, "pixel": [x, y]})
        self.track["samples"] = samples

    def test_move_or_merge(self):
        self.trajectory()
        original = self.calls.copy()
        self.assertEqual(correct(self.track, self.signal, self.calls)[0], [(2.0, 0.72)])
        self.assertEqual(self.calls, original)
        self.assertEqual(
            correct(self.track, self.signal, self.calls + [(2.0, 0.95)])[0],
            [(2.0, 0.95)],
        )
        pair = self.calls + [(2.3, 0.7)]
        self.assertEqual(correct(self.track, self.signal, pair)[0], pair)

    def test_abandoned_and_incomplete(self):
        self.trajectory(strike=False)
        self.assertEqual(correct(self.track, self.signal, self.calls)[0], [])
        self.track["samples"] = self.track["samples"][:60]
        self.assertEqual(correct(self.track, self.signal, self.calls)[0], self.calls)

    def test_protect_other_rally_shots(self):
        for kw in [{"incoming": True}, {"sideways": 500}]:
            self.trajectory(**kw)
            self.assertEqual(
                correct(self.track, self.signal, self.calls)[0], self.calls
            )
        self.trajectory()
        self.assertEqual(
            correct(self.track, self.signal, [(0.2, 0.9), *self.calls])[1], []
        )
        self.signal["probabilities"][120][0] = 0.05
        self.assertEqual(correct(self.track, self.signal, self.calls)[0], self.calls)

    def test_reject_mixed_sources(self):
        self.trajectory()
        self.signal["id"] = "other"
        with self.assertRaises(ValueError):
            correct(self.track, self.signal, self.calls)
