import unittest

import numpy as np
import torch

from court_contacts import additions, bend, recover
from court_paths import build_view, link
from service_phase import PHASES, evaluate, load, synthetic


class CourtTests(unittest.TestCase):
    def setUp(self):
        self.tr = {
            "id": "x",
            "video_sha256": "same",
            "camera": {
                "position_m": [-10, 5.485, 2],
                "world_to_camera": [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
                "image_size_px": [1920, 1088],
                "principal_px": [960, 544],
                "focal_px": [1600, 1600],
            },
            "frame_times_s": (np.arange(24) / 60).tolist(),
            "samples": [],
        }
        self.raw = {
            "video_sha256": "same",
            "blobs": [
                [[900 + 4 * i, 500, 1], [120 + 3 * i, 410, 2]] for i in range(24)
            ],
        }
        self.weak = {
            "video_sha256": "same",
            "different": 0,
            "weak": [[] for i in range(24)],
        }

    def test_two_balls(self):
        tr = build_view(self.tr, self.raw, self.weak)
        self.assertEqual(len(tr["samples"]), 24)
        self.assertEqual(tr["samples"][-1]["pixel"], [992, 500])
        self.assertFalse(self.tr["samples"])

    def test_crossing_with_gap(self):
        # A distractor crosses the flight during a short dropout.
        clock = np.arange(16) / 60
        frames = [[[i * 6, 100, 1], [90 - i * 6, 102, 2]] for i in range(16)]
        frames[7] = frames[7][1:]
        frames[8] = frames[8][1:]
        paths = link(clock, frames)
        self.assertEqual(
            sorted([(p[0][1], p[-1][1]) for p in paths]), [(0, 90), (90, 0)]
        )

    def test_source_checks(self):
        for item in (
            dict(self.weak, different=1),
            dict(self.weak, video_sha256="wrong"),
            dict(self.weak, weak=[]),
        ):
            with self.assertRaises(ValueError):
                build_view(self.tr, self.raw, item)
        with self.assertRaises(ValueError):
            recover(self.tr, [], {"alt": (dict(self.tr, id="y"), {})}, None, None)

    def test_motion_optional(self):
        with self.assertRaises(ValueError):
            build_view(
                self.tr, self.raw, self.weak, pose={"id": "y", "video_sha256": "same"}
            )
        self.assertEqual(
            build_view(self.tr, dict(self.raw, blobs=[[]] * 24), self.weak)["samples"],
            [],
        )

    def test_delayed_score(self):
        u = np.arange(-20, 31) / 60
        obs = np.c_[
            u, 50 * np.minimum(5 * u, 0), 50 * (4.905 * u * u + 4 * np.maximum(0, u))
        ]
        self.assertAlmostEqual(bend(obs, 0.12, 50), 0)
        self.assertIsNone(bend(obs[u < 0], 0.12, 50))
        obs[:, 1:] = 0
        self.assertIsNone(bend(obs, 0.12, 50))

    def test_duplicate_suppression(self):
        a = {"arm": 0.5, "time": 2, "event": 0.7, "phase": 0.9, "before": 7, "after": 8}
        b = dict(a, time=2.04, event=0.8)
        base = [(1, 0.9)]
        calls, changes = additions(base, {"a": [a], "b": [b]})
        self.assertEqual(calls, base + [(2.04, 0.8)])
        self.assertEqual(len(changes), 1)
        self.assertEqual(base, [(1, 0.9)])

    def test_zoom_only_return(self):
        base = [(1.0, 0.7)]
        q = {
            "time": 2.0,
            "event": 0.8,
            "phase": 0.9,
            "before": 8,
            "after": 8,
            "arm": 0.0,
        }
        views = {"full": [], "crop": [q]}
        self.assertEqual(additions(base, views)[0], base)
        self.assertEqual(len(additions(base, views, guard=False)[0]), 2)
        q["arm"] = 0.4
        self.assertEqual(len(additions(base, views)[0]), 2)

    def test_service_requires_evidence(self):
        a = {"time": 1, "event": 0.6, "serve": 0.95, "departure": True}
        self.assertEqual(additions([], {"a": [a]})[0], [(1, 0.6)])
        for b in (dict(a, serve=0.1), dict(a, departure=False)):
            self.assertFalse(additions([], {"a": [b]})[0])

    def test_phase_checkpoint(self):
        x, y = synthetic(np.random.default_rng(91), 96)
        self.assertEqual(set(np.unique(y)), set(range(len(PHASES))))
        net = load()
        with torch.no_grad():
            p = net(torch.from_numpy(x).transpose(1, 2)).argmax(1).numpy()
        for label in (3, 4):
            self.assertGreater((p[y == label] == label).mean(), 0.65)
        self.assertFalse(evaluate(net, self.tr, [0]).any())
