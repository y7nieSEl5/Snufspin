import unittest

import numpy as np

from contact_refinement import alternatives, apply, propose
from serve_arc import proposals


class ArcTests(unittest.TestCase):
    def arc(self, change=4):
        t = np.arange(-65, 28) / 60
        z = np.maximum(0, t)
        a = np.c_[
            t + 1.5, 0.5 * t, 2.7 - 4 * t - 4.905 * t * t + change * z - 6 * z * z
        ]
        return a[abs(t + 0.5) > 0.24]

    def test_down_line_without_peak_or_apex(self):
        a = self.arc()
        (q,) = proposals({"base": a, "multi": a}, [])
        self.assertAlmostEqual(q["time"], 1.5)
        self.assertIsNone(q["previous"])

    def test_smooth_descent_or_missing_departure(self):
        for a in (self.arc(0), self.arc()[:-20]):
            self.assertEqual(list(proposals({"base": a}, [])), [])

    def test_protect_rally_and_existing_contact(self):
        for calls in ([(0.2, 0.8), (1.2, 0.8)], [(1.47, 0.7)], [(1.55, 0.8)]):
            self.assertEqual(list(proposals({"base": self.arc()}, calls)), [])

    def test_toss_call_replaced(self):
        calls = [(1.19, 0.8)]
        rows = list(proposals({"base": self.arc()}, calls))
        out, edits = apply(calls, rows)
        self.assertEqual([t for t, _ in out], [1.5])
        self.assertEqual(edits[0]["previous"], 1.19)
        self.assertEqual(calls, [(1.19, 0.8)])


class RefinementTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(150) / 60
        p = np.zeros((150, 3))
        p[120, 0] = 0.85
        self.frame = {"frame_times_s": self.t.tolist(), "probabilities": p.tolist()}
        self.alt = np.c_[self.t, np.zeros_like(self.t), np.ones_like(self.t)]
        self.raw = self.alt.copy()
        self.raw[:, 1] = 8
        self.calls = [(0.5, 0.9)]

    def candidates(self, phase=0.9):
        return list(
            alternatives(
                self.raw,
                self.alt,
                self.t,
                self.frame,
                self.t,
                np.full(len(self.t), phase),
                self.calls,
            )
        )

    def test_timing_requires_reacquisition(self):
        self.calls.append((1.85, 0.9))
        self.assertFalse(self.candidates())
        self.raw[122:] = self.alt[122:]
        (q,) = self.candidates()
        self.assertEqual(q["time"], self.t[122])
        self.assertEqual(q["previous"], 1.85)
        self.raw[110] = self.alt[110]
        self.assertFalse(self.candidates())

    def test_near_flight(self):
        self.alt[:, 2] = -4
        self.assertFalse(self.candidates())
        self.alt[:, 2] += 15 * np.maximum(self.t - 2, 0)
        self.assertFalse(self.candidates(0.4))
        (q,) = self.candidates()
        self.assertEqual(q["reason"], "near")
        self.raw = self.alt
        self.assertFalse(self.candidates())

    def test_failed_swap_preserves_call(self):
        calls = [(1, 0.6), (1.55, 0.7)]
        row = {"reason": "timing", "time": 1.2, "previous": 1, "score": 0.9}
        self.assertEqual(apply(calls, [row]), (calls, []))
        self.assertEqual(apply(calls[:1], [row], ["near"]), (calls[:1], []))

    def test_clock_and_source(self):
        tr = {
            "id": "a",
            "video_sha256": "same",
            "frame_times_s": [0, 0.1],
            "samples": [],
        }
        for calls, pose in [([(0.07, 0.6)], None), ([], dict(tr, id="b"))]:
            with self.assertRaises(ValueError):
                propose(tr, calls, {}, pose, None)
