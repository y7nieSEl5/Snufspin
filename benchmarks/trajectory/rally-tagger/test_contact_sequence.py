import unittest

import numpy as np

from contact_sequence import candidates, contacts, fit, predict, select, support
from sequence_eval import diagnostics, train
from swing_support import side, swings


class ContactSequenceTest(unittest.TestCase):
    def setUp(self):
        times = np.arange(60) / 60
        self.track = {
            "id": "one",
            "video_sha256": "video",
            "frame_times_s": times.tolist(),
            "camera": {
                "position_m": [30, 0, 2],
                "world_to_camera": np.eye(3).tolist(),
                "principal_px": [400, 400],
                "focal_px": [800, 800],
            },
            "samples": [],
        }
        scores = np.zeros((60, 3))
        scores[[4, 23], 0] = [0.6, 0.7]
        self.signal = {
            "id": "one",
            "classes": ["hit", "bounce", "net"],
            "frame_times_s": times.tolist(),
            "probabilities": scores.tolist(),
        }
        self.pose = {
            "id": "one",
            "video_sha256": "video",
            "frames": [],
            "timestamps_s": [],
        }

    def test_keep_fast_exchange_without_pose(self):
        items = candidates(self.track, self.signal)
        self.assertEqual(len(items), 2)
        model = {"intercept": 1.0, "weights": np.zeros_like(items[0][1])}
        base = contacts(self.track, self.signal, model)
        self.assertEqual(len(base), 2)
        self.assertEqual(base, contacts(self.track, self.signal, model, self.pose))
        self.assertEqual(len(select(base, gap=0.55)), 1)

    def test_weak_support_only_adds(self):
        calls = [(1, 0.51), (2, 0.3), (3, 0.22)]
        self.assertEqual(
            [t for t, _ in select(support(calls, np.array([[2, 0, 3]])))], [1, 2]
        )
        self.assertEqual(support(calls, np.empty((0, 3))), calls)

    def test_clock_and_source_guards(self):
        self.signal["frame_times_s"][13] += 0.001
        with self.assertRaises(ValueError):
            candidates(self.track, self.signal)
        with self.assertRaises(ValueError):
            swings({**self.pose, "video_sha256": "other"}, self.track)
        with self.assertRaises(ValueError):
            train([{"suite": "t1"}])

    def test_camera_side(self):
        a = np.ones((17, 3))
        b = a.copy()
        b[9, 0] += 30

        def person(x):
            return {
                "visible": True,
                "track_id": "person",
                "keypoints": x,
                "box_xyxy_px": [0, 0, 50, 100],
            }

        report = {
            **self.pose,
            "timestamps_s": [0, 0.1],
            "frames": [{"near": [person(x)], "far": [person(a)]} for x in (a, b)],
        }
        motion = swings(report, self.track)
        np.testing.assert_allclose(motion, [[0.05, 0, 3]])
        self.assertEqual(side(motion, 0.05), "unknown")

    def test_logistic_and_double_detection(self):
        x = np.array([[-1, 0], [1, 0], [-1, 0], [1, 0]])
        model = fit(x, np.array([0, 1, 0, 1]))
        self.assertEqual(len(select(predict(list(enumerate(x)), model))), 2)
        row = {
            "truth": [1.0, 3.0],
            "raw": [(0.4, 0.7), (0.8, 0.8), (3.0, 0.9)],
            "context": [(0.99, 0.6), (3.0, 0.9)],
            "motion": np.empty((0, 3)),
        }
        result = diagnostics(row)
        self.assertEqual(result["two_unmatched_calls_within_1s"], 1)
        self.assertEqual(result["double_recovered"], 1)
        self.assertEqual(result["unchanged"], 1)
