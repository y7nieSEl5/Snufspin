import importlib.util
import unittest
from pathlib import Path

import numpy as np

from phase_contacts import infer
from test_shot_attributes import sample

if importlib.util.find_spec("torch"):
    from contact_timing import PAD, load_timing, timing
    from phase_fit import fit, targets
    from phase_model import (
        combine,
        continuous,
        decode,
        grid,
        load_phase,
        observations,
        phases,
        recover,
        with_pixels,
    )
    from phase_restart import restart


class FallbackTests(unittest.TestCase):
    def test_no_pose(self):
        tr, _, _ = sample()
        signal = {
            "id": tr["id"],
            "frame_times_s": tr["frame_times_s"],
            "classes": ["hit", "bounce", "net"],
            "probabilities": [[0.0, 0.0, 0.0]] * 31,
        }
        self.assertEqual(infer(tr, signal, {}), [])


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional phase model")
class PhaseTests(unittest.TestCase):
    def setUp(self):
        self.s = np.arange(61) / 30
        self.m = np.zeros((61, 2, 4))
        self.x = np.zeros((61, 12))
        self.z = np.zeros((61, 3))

    def decode(self, base=()):
        return decode(self.s, list(base), self.s, self.m, self.x, self.z)

    def test_dense_centers_match_existing_net(self):
        tr, _, report = sample()
        model = load_timing(Path(__file__).with_name("timing-ensemble.npz"))
        y = continuous(tr, report, model)
        self.assertEqual(y.shape, (len(grid(tr)), 2, 4))
        logits = timing(model, tr, report, [0.6])[0][0][2][:, PAD]
        np.testing.assert_allclose(y[18, 0, :2], 1 / (1 + np.exp(-logits)), atol=1e-5)
        self.assertFalse(y[:, 1].any())
        self.assertFalse(continuous(tr, None, model).any())
        with self.assertRaises(ValueError):
            continuous(tr, dict(report, id="other"), model)
        net = load_phase(Path(__file__).with_name("phase-earlier.npz"))
        self.assertEqual(phases(net, self.x.astype(np.float32)).shape, (61, 3))

    def test_evidence_and_spacing(self):
        self.m[30, 0, :2] = 0.95
        self.z[30, 0] = 0.95
        self.assertEqual(self.decode(), [])
        self.x[30, 0] = 0.35
        self.assertEqual(self.decode()[0][0], 1)
        self.assertEqual(self.decode([(0.7, 0.6)]), [(0.7, 0.6)])
        self.m[30, 0, 1] = 0.1
        self.m[30, 1, 1] = 0.95
        self.assertEqual(self.decode(), [])

    def test_early_needs_observed_motion_and_later_contact(self):
        base = [(0.4, 0.7), (1.0, 0.8)]
        self.z[12, 1:] = 0.95
        self.m[12, 0, :2] = 0.01
        self.assertEqual(self.decode(base), base)
        self.z[30, 0] = 0.9
        self.m[30, 1, :2] = 0.8
        self.assertEqual(self.decode(base), base[1:])
        self.z[12, 2] = 0
        self.assertEqual(self.decode(base), base)
        self.z[12, 2] = 0.95
        self.m[12] = 0
        self.assertEqual(self.decode(base), base)

    def test_gap_does_not_overwrite_or_bypass_no_pose(self):
        self.x[:, 3] = 1
        self.z[30, 0] = 0.9
        base = (self.m, self.x, self.z, [])
        gap = (self.m, self.x, self.z, [(1.0, 0.9)])
        self.assertEqual(combine(self.s, self.s, base, gap), [])
        self.m[30, 0, 0:2] = 0.2
        self.assertEqual(combine(self.s, self.s, base, gap), gap[3])
        self.assertEqual(combine(self.s, self.s, (*base[:3], [(0.8, 0.7)]), gap), [(0.8, 0.7)])

    def test_measured_runs_only(self):
        clock = np.arange(12) / 60
        obs = np.c_[np.arange(12) * 6.0, np.zeros(12)]
        points = np.zeros((12, 2, 4))
        points[:, 0, :2] = obs
        points[:, 0, 2] = 50
        masked = obs.copy()
        masked[3:9] = np.nan
        points[6, 0, 2] = 0
        out = recover(clock, masked, points)
        self.assertTrue(np.isnan(out[6]).all())
        keep = np.arange(12) != 6
        np.testing.assert_array_equal(out[keep], obs[keep])
        points[:] = 0
        np.testing.assert_array_equal(recover(clock, masked, points), masked)
        tr, _, report = sample()
        with self.assertRaises(ValueError):
            with_pixels(tr, {"video_sha256": "other"})
        with self.assertRaises(ValueError):
            restart(tr, dict(report, id="wrong"), points)
        with self.assertRaises(ValueError):
            observations(dict(tr, samples=tr["samples"][::-1]))

    def test_restart_requires_five_measurements(self):
        tr, _, report = sample()
        tr["samples"] = []
        points = np.zeros((31, 1, 4))
        points[:5, 0] = [[135 + 6 * i, 100, 70, 30] for i in range(5)]
        self.assertEqual(len(restart(tr, report, points)["samples"]), 5)
        points[4] = 0
        self.assertEqual(restart(tr, report, points)["samples"], [])

    def test_training_excludes_test_clips_and_uncertain_times(self):
        with self.assertRaises(ValueError):
            fit({}, ["t2"])
        tr, _, _ = sample()
        y = targets(
            {
                "track": tr,
                "truth": [0.8],
                "bounces": [0.4],
                "unknown_s": [[0.1, 0.2]],
                "approx_s": [0.9],
            }
        )
        self.assertEqual(y[12, 1], 1)
        self.assertEqual(y[12, 2], 1)
        self.assertEqual(y[24, 0], 1)
        self.assertEqual(y[4, 3], 0)
        self.assertEqual(y[27, 3], 0)
