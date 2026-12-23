import unittest

import numpy as np
import torch
from diagnostics import support
from evaluate import ARMS, calibrate, design, peaks, pool
from propose import alternate, interaction, points, rank, segments


class SegmentTests(unittest.TestCase):
    def setUp(self):
        self.ts = np.arange(12) * 0.02
        self.frames = [[(100 + 18 * i, 222 - 7 * i, 30)] for i in range(12)]

    def test_reverse_fast_flight(self):
        a, obs = segments(self.ts, self.frames, False)
        b, rev = segments(-self.ts[::-1], self.frames[::-1], True)
        self.assertGreater(len(a), 4)
        for row, trace in zip(a, obs):
            i = int(row[0])
            j = np.flatnonzero(b[:, 0] == 11 - i).item()
            np.testing.assert_allclose(row[1:3], b[j, 1:3])
            np.testing.assert_allclose(row[3:5], [900, -350])
            np.testing.assert_allclose(row[3:5], -b[j, 3:5])
            np.testing.assert_equal(trace[:, 1:], rev[j, :, 1:])
            self.assertTrue((trace[trace[:, 0] >= 0, 0] <= i).all())

    def test_gap_and_static(self):
        times = np.array([0.0, 0.03, 0.11, 0.14])
        for mode in (False, True):
            self.assertEqual(len(segments(times, self.frames[:4], mode)[0]), 0)
            self.assertEqual(len(segments(self.ts, self.frames[:1] * 12, mode)[0]), 0)
            self.assertEqual(len(segments(self.ts, [[]] * 12, mode)[0]), 0)

    def test_alternate_native_frames(self):
        a, obs = alternate(self.ts, self.frames, True)
        self.assertEqual(set(a[:, 0] % 2), {0, 1})
        for row, trace in zip(a, obs):
            ids = trace[trace[:, 0] >= 0, 0]
            self.assertEqual(ids[0], row[0])
            np.testing.assert_equal(np.diff(ids), 2)
            np.testing.assert_equal(trace[: len(ids), 1], 100 + 18 * ids)
            np.testing.assert_allclose(row[3:5], [900, -350])

    def test_contact_projection(self):
        player = np.array([[0, 100, 222, 80, 0, 0, 9, 9]], float)
        for mode in (False, True):
            legs, _ = segments(self.ts, self.frames, mode)
            x, win, _ = rank(self.ts, player, legs, mode, True, np.array([960, 540]))
            self.assertEqual(bool(x[0, 0]), mode)
            self.assertEqual(win[0] >= 0, mode)
            self.assertAlmostEqual(x[0, 7], 0.0)
        self.assertGreater(points(self.frames, player, True)[0, 0], 0)

    def test_strict_observation_support(self):
        _, trace = segments(self.ts, self.frames, True)
        clicks = {i: [100 + 18 * i, 222 - 7 * i] for i in [0, 1, 2]}
        self.assertEqual(support(trace, clicks, None).max(), 3)
        clicks[1][0] += 13
        self.assertEqual(support(trace, clicks, None).max(), 2)


class ScoringTests(unittest.TestCase):
    def test_masks_never_leak_to_interactions(self):
        z = {
            src + s: np.ones((3, 5 if not s else 17))
            for src in ARMS[:2]
            for s in ("", "_in", "_out")
        }
        for src, other in [("motion", "wasb"), ("wasb", "motion")]:
            before = design(z, src)
            for key in z:
                if key.startswith(other):
                    z[key] *= 14
            np.testing.assert_equal(before, design(z, src))
            self.assertFalse(np.array_equal(before, design(z, "both")))
        self.assertFalse(interaction(np.zeros((1, 17)), np.ones((1, 17))).any())

    def test_max_competing_players_and_empty_frame(self):
        logits = torch.tensor([[1.0, 2.0, 4.0]] * 3)
        a = pool(
            logits, torch.tensor([0, 0, 1]), 3, torch.tensor([[True, True, False]] * 3)
        )
        torch.testing.assert_close(a, torch.tensor([[2.0, -15.0, -15.0]] * 3))

    def test_dead_time_and_locked_calls(self):
        ts = np.arange(30) * 0.05
        ref = {"unknown_s": [(0.9, 1.1)], "approx_s": [1.3]}
        rows = list(peaks(ts, np.ones(len(ts)), ref, [0.4]))
        self.assertTrue(rows)
        for _, t in rows:
            self.assertGreaterEqual(abs(t - 0.4), 0.45 - 1e-9)
            self.assertFalse(0.9 <= t < 1.1)
            self.assertGreater(abs(t - 1.3), 0.1)

    def test_out_of_fold_threshold(self):
        rows = [(0.9, "a", 1.0), (0.8, "a", 2.0), (0.7, "a", 3.0)]
        self.assertEqual(
            calibrate({"a": [1.0, 2.0]}, rows, rows[1:], {"a": [1.0]}), (0.8, 0.7)
        )


if __name__ == "__main__":
    unittest.main()
