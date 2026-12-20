import copy
import json
import unittest
from unittest.mock import patch

import numpy as np

from contact_ownership import detect, displaced, splice, unrelated, wrist_motion


class OwnershipTests(unittest.TestCase):
    def setUp(self):
        self.times = np.arange(201) / 50
        self.source = {"id": "synthetic", "video_sha256": "a"}
        camera = {
            "position_m": [-5, 5.485, 2],
            "world_to_camera": [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
            "principal_px": [960, 500],
            "image_size_px": [1920, 1080],
            "focal_px": [1200, 1200],
        }
        self.views = {}
        for name in ("base", "far", "restart"):
            tr = {
                **self.source,
                "camera": camera,
                "frame_times_s": self.times.tolist(),
                "samples": [],
            }
            fr = {
                "id": "synthetic",
                "classes": ["hit", "bounce", "net"],
                "frame_times_s": self.times.tolist(),
                "probabilities": [[0, 0, 0] for _ in self.times],
            }
            self.views[name] = (tr, fr)
        self.old = {**self.source, "hits_s": []}
        self.pose = {
            **self.source,
            "timestamps_s": self.times.tolist(),
            "frames": [{"far": [self.person(u)], "near": []} for u in self.times],
        }

    def person(self, u):
        joints = [[960, 530, 1] for _ in range(17)]
        joints[9][0] += 300 * (u - 1)
        return {
            "visible": True,
            "edge_clipped": False,
            "track_id": "p",
            "box_xyxy_px": [930, 480, 990, 580],
            "keypoints": joints,
        }

    def add(self, view, i, j, fn):
        self.views[view][0]["samples"].extend(
            {"time_s": u, "pixel": fn(u)} for u in self.times[i:j]
        )

    def select(self, *passes):
        return detect(self.views, self.pose, self.old, {}, passes)

    def test_switch_needs_coexistence(self):
        u = self.times
        far = np.c_[u, 900 + 150 * u, 650 - 200 * u]
        primary = far.copy()
        primary[u < 1, 1] += 650
        self.assertTrue(splice(primary, far, 1, 1))
        self.assertIsNone(splice(primary, far[u >= 1], 1, 1))
        primary[45:49] = far[45:49]
        self.assertIsNone(splice(primary, far, 1, 1))

    def test_edge_exit_and_rally_protected(self):
        self.old["hits_s"] = [1]
        self.add("far", 35, 65, lambda t: [900 + 130 * t, 650 - 200 * t])
        self.add("base", 35, 50, lambda t: [(1 - t) * 250, 400])
        self.add("base", 50, 65, lambda t: [900 + 130 * t, 650 - 200 * t])
        self.assertEqual(self.select("continuity")["hits_s"], [1])
        for s in self.views["base"][0]["samples"][:15]:
            s["pixel"][0] += 400
        self.assertEqual(self.select("continuity")["hits_s"], [])
        self.old["hits_s"] = [1, 2]
        self.assertEqual(self.select("continuity")["hits_s"], [1, 2])

    @patch("contact_ownership.correct", return_value=([], [("paired", 1, None)]))
    def test_paired_toss_requires_a_cut(self, _):
        self.old["hits_s"] = [1, 2]
        self.add("base", 51, 60, lambda t: [960, 500 - 100 * (t - 1)])
        self.assertEqual(self.select("continuity")["hits_s"], [1, 2])
        self.views["base"][0]["samples"][-1]["pixel"][0] = 50
        self.assertEqual(self.select("continuity")["hits_s"], [2])

    @patch("contact_ownership.predict", return_value=[(1, 0.8)])
    def test_one_sided_far_return_without_seed(self, _):
        for n in ("far", "restart"):
            self.add(n, 52, 62, lambda t: [960 + 20 * (t - 1), 530 - 160 * (t - 1)])
        before = copy.deepcopy(self.views)
        result = self.select("compact")
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["hits_s"], [1])
        self.assertEqual(result["ownership_added"][0]["hand"], "left")
        self.assertEqual(self.views, before)
        self.assertEqual(self.old["hits_s"], [])
        self.old["hits_s"] = [0.7]
        self.assertEqual(self.select("compact")["hits_s"], [0.7])

    def test_motion_cannot_cross_players_or_hands(self):
        for frame in self.pose["frames"]:
            p = frame["far"][0]
            p["keypoints"][9][0] += 250
            quiet = self.person(1)
            quiet["track_id"] = "other"
            frame["far"].append(quiet)
        self.assertIsNone(
            wrist_motion(self.pose, self.times, "far", 1, np.array([960, 530]))
        )

    def test_direction_of_displaced_ball(self):
        u = self.times
        points = np.c_[u, 300 - 200 * u, 500 - 100 * u]
        center = np.array([960, 500])
        self.assertTrue(displaced(points, 1, center, 40))
        points[:, 1] = 200 * u
        self.assertFalse(displaced(points, 1, center, 40))

    def test_visible_player_near_ball_vetoes_rejection(self):
        pts = np.c_[self.times, 200 + 50 * self.times, 500 + 20 * self.times]
        pts = pts[45:56]
        self.assertTrue(unrelated(self.pose, self.times, pts, 1, 0.35))
        pts[:, 1] = 960
        self.assertFalse(unrelated(self.pose, self.times, pts, 1, 0.35))

    def test_empty_pose_is_not_negative_evidence(self):
        pts = np.array([[1, 100, 100]])
        self.assertFalse(unrelated({"frames": []}, np.array([]), pts, 1, 0.4))

    def test_identity_and_clocks(self):
        self.pose["video_sha256"] = "b"
        with self.assertRaises(ValueError):
            self.select()
        self.pose["video_sha256"] = "a"
        self.views["restart"][1]["frame_times_s"][1] += 0.01
        with self.assertRaises(ValueError):
            self.select()

    def test_empty_inputs_and_invalid_calls(self):
        self.assertEqual(
            self.select("continuity", "compact", "attribution")["hits_s"], []
        )
        self.old["hits_s"] = [1, 1]
        with self.assertRaises(ValueError):
            self.select()
        with self.assertRaises(ValueError):
            self.select("unknown")
