import unittest

from flight_retry import clean
from shot_attributes import classify
from swing_path import path, revise, spin_evidence
from test_shot_attributes import sample


class PathTests(unittest.TestCase):
    def test_mirrors_and_handedness(self):
        for side, direction in [("near", 1), ("far", -1)]:
            for hand, idx, sign in [("right", 10, 1), ("left", 9, -1)]:
                for stroke, swing in [("forehand", 1), ("backhand", -1)]:
                    _, _, pose = sample()
                    for t, frame in zip(pose["timestamps_s"], pose["frames"], strict=True):
                        p = frame["near"][0]
                        if t < 0.6:
                            x, y = 23, 110
                        else:
                            x, y = -12, 80
                        p["keypoints"][idx] = [100 + x * sign * direction * swing, y, 1]
                    item = {"side": side, "track_id": "near-1", "speed": 2, "dx": 0.21}
                    m = path(pose, 0.6, item, hand)
                    self.assertEqual(m["path_vote"], stroke)
                    self.assertEqual(revise("backhand" if swing == 1 else "forehand", m), stroke)

    def test_weak_conflict(self):
        self.assertIsNone(revise("backhand", {"path_vote": "forehand", "sweep": 0.15, "lift": 0.1}))
        self.assertIsNone(revise("forehand", {"unclear": True}))
        self.assertEqual(revise("forehand", {}), "forehand")

    def test_stationary_occluder(self):
        _, _, pose = sample()
        for f in pose["frames"]:
            f["near"][0]["keypoints"][10] = [112, 90, 1]
        item = {"side": "near", "track_id": "near-1", "speed": 0.1, "dx": 0.15}
        self.assertTrue(path(pose, 0.6, item, "right")["unclear"])

    def test_pose_optional(self):
        track, calls, _ = sample()
        out = classify(track, calls, swing_path=True)["shots"]
        self.assertEqual([s["time_s"] for s in out], [0.1, 0.6])
        self.assertTrue(all(s["stroke"] is s["spin_hint"] is None for s in out))
        with self.assertRaises(ValueError):
            classify(track, calls, retry_fits={})

    def test_hint_distinct_from_fitted_spin(self):
        motion = {"lift": 0.23}
        self.assertEqual(spin_evidence({}, {}, 70, "forehand", motion)[:2], (None, "topspin"))
        self.assertEqual(spin_evidence({}, {}, 0, "forehand", motion)[:2], (None, None))
        self.assertEqual(spin_evidence({}, {}, 70, None, {})[:2], (None, None))
        self.assertEqual(
            spin_evidence({"spin": "flat"}, {}, 70, "forehand", motion)[:2], ("flat", None)
        )
        self.assertEqual(
            spin_evidence({"spin": "slice"}, {}, 70, "backhand", motion)[:2], (None, None)
        )

    def test_fit_quality_and_conflict(self):
        def result(rms, base=None):
            return spin_evidence({"spin": base}, {"spin": "topspin", "rms_px": rms}, None, None, {})

        self.assertEqual(result(3)[0], "topspin")
        self.assertIsNone(result(5)[0])
        self.assertEqual(result(3, "flat"), (None, None, "conflicting estimates"))

    def test_off_path_excursion_removed(self):
        samples = [{"time_s": i / 60, "pixel": [500 + i * 3, 180]} for i in range(42)]
        shot = {
            "id": "original",
            "input": {"camera": {"focal_px": [1700, 1700]}, "detections": samples},
        }
        self.assertIsNone(clean(shot))
        samples[15]["pixel"] = [100, 490]
        second = clean(shot)
        self.assertEqual(second["input"]["detections"], samples[:15] + samples[16:])
        self.assertEqual(len(samples), 42)
        self.assertTrue(second["id"].startswith("original-retry-"))
        samples[2]["pixel"][0] += 1
        self.assertNotEqual(second["id"], clean(shot)["id"])
        samples[2]["time_s"] = 0
        with self.assertRaises(ValueError):
            clean(shot)
