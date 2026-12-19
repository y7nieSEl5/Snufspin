import unittest
from types import SimpleNamespace

import numpy as np

from competitive_hits import compete
from contact_flights import cloud, impact, serves


class ContactCompetitionTests(unittest.TestCase):
    def setUp(self):
        self.clock = np.arange(201) / 100
        self.swing = np.zeros((201, 2))
        self.phase = np.zeros(201)
        self.phase[100] = 0.95

    def choose(self, calls, service=(), exchange=(), near=()):
        return compete(
            calls,
            self.clock,
            self.clock,
            self.phase,
            self.swing,
            service,
            exchange,
            near,
        )["hits_s"]

    def test_duplicate_on_either_side(self):
        for t in (0.73, 1.27):
            self.assertEqual(self.choose([1.0, t]), [1.0])

    def test_opposing_volleys_and_ambiguous_pair(self):
        self.swing[100, 0] = self.swing[130, 1] = 0.8
        self.assertEqual(self.choose([1.0, 1.3]), [1.0, 1.3])
        self.assertEqual(self.choose([0.2, 0.5]), [0.2, 0.5])

    def test_competing_toss_and_late_proposals(self):
        serve = SimpleNamespace(time=1.001, before=15, after=6)
        calls = [0.84]
        self.assertEqual(
            self.choose(
                calls, [serve], [SimpleNamespace(time=0.98, support=9)], [1.03]
            ),
            [1.0],
        )
        self.assertEqual(calls, [0.84])
        self.assertEqual(self.choose([0.65, 1.14], [serve]), [1.14])
        self.assertEqual(self.choose([0.5, 0.84], [serve]), [0.5, 1.0])
        self.assertEqual(self.choose([0.84, 1.32], [serve]), [0.84, 1.32])

    def test_unseen_sources_fail_closed(self):
        tr = {"frame_times_s": [0.0, 0.1], "video_sha256": "a"}
        for bad in [
            {"video_sha256": "b", "blobs": [[], []]},
            {"video_sha256": "a", "blobs": [[]]},
        ]:
            with self.assertRaises(ValueError):
                cloud(tr, [bad])

    def test_service_with_occlusion_and_second_ball(self):
        u = np.arange(-30, 14) / 30
        x = 0.3 * u - 6 * np.maximum(0, u)
        y = 2.6 - 3 * u - 4.905 * u * u + 4 * np.maximum(0, u)
        pts = np.column_stack((1 + u, x, y))[abs(u) > 0.07]
        other = np.column_stack((1 + u, 2 + u, 2 + u * 0))
        a = np.vstack([pts, other])
        fits = list(serves(a[np.argsort(a[:, 0])]))
        self.assertEqual(len(fits), 1)
        self.assertAlmostEqual(fits[0].time, 1.0, delta=0.08)

    def test_unhit_toss_and_stationary_ball(self):
        u = np.arange(-36, 21) / 30
        for y in (2.6 - 3 * u - 4.905 * u * u, np.full_like(u, 2.7)):
            a = np.column_stack((1.2 + u, 0.3 * u, y))
            self.assertEqual(list(serves(a)), [])

    def test_signed_reversal_with_displaced_event_peak(self):
        u = np.arange(-22, 23) / 60
        a = np.column_stack((1 + u, 4 * abs(u), 1.5 - 2 * u - 4.905 * u * u))
        r = impact(a, 0.87)
        self.assertAlmostEqual(r.time, 1.0, delta=0.04)
        self.assertLess(r.vx, 0)
        self.assertGreater(r.wx, 0)
        self.assertIsNone(impact(a[u < 0], 1.2))

    def test_fast_bounce_vs_return(self):
        from contact_flights import returns

        times = np.arange(121) / 60
        u = times - 1.0
        probs = np.zeros((121, 3))
        probs[60, 0] = 0.8
        frame = {"frame_times_s": times, "probabilities": probs}
        tr = {
            "samples": [],
            "camera": {
                "position_m": [-6, 5, 2],
                "focal_px": [1200, 1200],
                "principal_px": [960, 540],
                "world_to_camera": [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
            },
        }
        for vy, wy, expected in [(-11, 8, 0), (-5, 12, 1)]:
            y = np.minimum(u, 0) * vy + np.maximum(u, 0) * wy - 4.905 * u * u
            a = np.column_stack((times, u, y))
            result = list(returns(a, tr, frame, [0.1], times, np.ones_like(times)))
            self.assertEqual(len(result), expected)
