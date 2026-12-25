import itertools
import unittest

import numpy as np
from contact_chain import edges, messages
from contact_flight import flight
from contact_geometry import refine_peaks
from contact_replay import match
from contact_verifier import labels, visual_features


class ContactTests(unittest.TestCase):
    def test_off_grid_contact_and_abstention(self):
        t = np.arange(-10, 11) / 60
        u = t - 0.013
        xy = np.column_stack([500 + 750 * u, 350 + 450 * abs(u)])

        def run(t, xy):
            row = {
                "camera": {"image_size_px": [1920, 1088]},
                "samples": [
                    {"time_s": 1 + stamp, "pixel": p} for stamp, p in zip(t, xy)
                ],
            }
            return refine_peaks(row, [(1, 0.91), (1, 0.39)], consensus=True)

        fitted, ignored = run(t, xy)
        self.assertAlmostEqual(fitted[0], 1.013, places=3)
        self.assertEqual(ignored, (1, 0.39, None))
        self.assertIsNone(run(t, np.column_stack([750 * t, 400 * t**2]))[0][2])
        self.assertIsNone(run(t[:10], xy[:10])[0][2])
        self.assertIsNone(run(t, np.column_stack([750 * t, 3 * abs(t)]))[0][2])

    def test_net_requires_bracketing(self):
        cam = {
            "position_m": [-6, 5, 4],
            "world_to_camera": [[0, 1, 0], [0, 0, -1], [1, 0, 0]],
            "focal_px": [1000, 1000],
            "principal_px": [960, 540],
            "image_size_px": [1920, 1080],
        }
        t = np.arange(1, 41) / 60
        xyz = np.column_stack([22 * t, 5 + t, 1.4 + 3 * t - 4.905 * t * t])
        q = (xyz - cam["position_m"]) @ np.array(cam["world_to_camera"]).T
        obs = np.column_stack([t, cam["principal_px"] + 1000 * q[:, :2] / q[:, 2:]])
        self.assertEqual(flight(cam, obs, 0, 0, 1)[-1], 1)
        self.assertEqual(flight(cam, obs[:20], 0, 0, 1)[-1], 0)
        self.assertFalse(flight(cam, obs, 0, None, 1).any())

    def test_chain_matches_enumeration(self):
        z = np.array([0.3, -0.5, 0.1])
        pair = np.array([-2.0, 1.0])
        states = np.array(list(itertools.product([0, 1], repeat=3)))
        products = states[:, 1:] * states[:, :-1]
        weights = np.exp(states @ z + products @ pair)
        p, b, logz = messages(z, pair)
        np.testing.assert_allclose(p, weights @ states / weights.sum())
        np.testing.assert_allclose(b, weights @ products / weights.sum())
        self.assertAlmostEqual(logz, np.log(weights.sum()))
        self.assertFalse(edges(np.array([0, 3]), [None, None]).any())

    def test_one_to_one(self):
        self.assertEqual(len(match([0.99, 1.01], [1.0])), 1)
        y = labels({"truth": [1], "times": np.array([0.91, 1.08])})
        np.testing.assert_array_equal(y, [0, 1])

    def test_missing_crops(self):
        x = visual_features(np.ones((2, 7, 2, 10)), np.array([True, False]))
        self.assertTrue(x[0].any())
        self.assertFalse(x[1].any())
