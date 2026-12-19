import unittest

import numpy as np

from hit_impulse_audit import flight


class FlightTests(unittest.TestCase):
    def setUp(self):
        self.t = np.array([-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15])
        self.points = np.column_stack([self.t, 100 + 200 * abs(self.t), 50 + 10 * self.t])

    def test_reversal_at_constant_speed(self):
        self.points[3, 1] = 800
        r = flight(self.points, 0.0)
        self.assertEqual(r["fit"], "clean")
        self.assertAlmostEqual(r["dv"], 400)
        self.assertAlmostEqual(r["ds"], 0)

    def test_one_sided_track(self):
        self.assertEqual(flight(self.points[1:], 0.0), {"fit": "sparse"})

    def test_switch_between_two_smooth_tracks(self):
        self.points[self.t > 0, 1] += 100
        r = flight(self.points, 0.0)
        self.assertEqual(r["fit"], "unstable")
        self.assertAlmostEqual(r["gap"], 100)
        self.assertAlmostEqual(r["rms"], 0)


if __name__ == "__main__":
    unittest.main()
