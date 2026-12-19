import json
import unittest

import numpy as np

from flight_bank import detect


class FlightBankTests(unittest.TestCase):
    def setUp(self):
        self.ts = np.arange(101) / 50
        cam = {
            "position_m": [-5, 5.485, 2],
            "world_to_camera": [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
            "principal_px": [960, 500],
            "image_size_px": [1920, 1080],
            "focal_px": [900, 900],
        }
        src = {"id": "a", "video_sha256": "a"}
        self.track = dict(src, camera=cam, frame_times_s=self.ts.tolist(), samples=[])
        self.old = dict(src, hits_s=[])
        joints = [[1180, 520, 0.9] for _ in range(17)]
        joints[9] = [1240, 475, 0.9]
        person = {
            "visible": True,
            "edge_clipped": False,
            "box_xyxy_px": [1090, 455, 1250, 655],
            "keypoints": joints,
        }
        self.pose = dict(
            src,
            timestamps_s=self.ts.tolist(),
            frames=[{"near": [person], "far": []} for _ in self.ts],
        )
        self.blobs = [[] for _ in self.ts]
        self.cache = dict(src, blobs=self.blobs)
        self.pixels = {
            "video_sha256": "a",
            "times": self.ts,
            "points": np.zeros((len(self.ts), 6, 4)),
        }

    def run_bank(self):
        result = detect(
            self.track, self.old, [self.cache], self.pose, pixels=self.pixels
        )
        json.dumps(result, allow_nan=False)
        return result

    def approach(self):
        for i in range(34, 50):
            self.blobs[i].append([1240 + 500 * (self.ts[i] - 1), 475, 3])

    def motion(self):
        for i in range(52, 59):
            dt = self.ts[i] - 1
            p = [1240 - 1300 * dt, 475 - 400 * dt]
            self.pixels["points"][i, 0] = [*p, 40, 5]
            if i == 55:
                self.blobs[i].append([*p, 0.18])

    def test_restart_from_empty_amid_stronger_distractor(self):
        self.approach()
        self.motion()
        for i, t in enumerate(self.ts):
            self.blobs[i].append([600 + 170 * t, 380, 20])
        result = self.run_bank()
        self.assertEqual(result["hits_s"], [1.0])
        (hit,) = result["flight_additions"]
        self.assertEqual(hit["kind"], "departure")
        self.assertTrue(all(x > 1000 for _, x, _, _ in hit["incoming"]))
        self.assertEqual({s for *_, s in hit["outgoing"]}, {"weak", "motion"})
        self.assertEqual(self.track["samples"], [])
        self.assertEqual(self.old["hits_s"], [])

    def test_no_motion_only_exit_or_duplicate_votes(self):
        self.approach()
        self.motion()
        self.blobs[55] = []
        self.assertEqual(self.run_bank()["hits_s"], [])
        self.motion()
        self.pixels["points"][:] = 0
        self.blobs[55] *= 10
        self.assertEqual(self.run_bank()["hits_s"], [])

    def test_missing_player(self):
        self.approach()
        self.motion()
        self.pose["frames"] = [{} for _ in self.ts]
        self.assertEqual(self.run_bank()["hits_s"], [])

    def test_crossing_is_not_a_turn(self):
        self.approach()
        for i in range(51, 67):
            dt = self.ts[i] - 1
            self.blobs[i].append([1240 - 650 * dt, 475 - 220 * dt, 2])
        self.assertEqual(self.run_bank()["hits_s"], [1.0])
        for i in range(51, 67):
            self.blobs[i].append([1240 + 500 * (self.ts[i] - 1), 475, 3])
        self.assertEqual(self.run_bank()["hits_s"], [])

    def test_far_toss_with_gap_and_no_pose(self):
        self.pose["frames"] = [{} for _ in self.ts]
        for i in range(24, 46):
            dt = self.ts[i] - 1
            self.blobs[i].append([900, 480 + 310 * dt * (0.4 + dt / 2), 2])
        self.assertEqual(self.run_bank()["hits_s"], [])
        for i in range(54, 68):
            self.blobs[i].append([900 + 300 * (self.ts[i] - 1), 480, 2])
        self.assertEqual(self.run_bank()["hits_s"], [1.0])
        self.old["hits_s"] = [0.2]
        self.assertEqual(self.run_bank()["hits_s"], [0.2])

    def test_outward_track_requires_player_coverage(self):
        self.old["hits_s"] = [1.0]
        self.track["samples"] = [
            {"time_s": t, "pixel": [550 - 150 * (t - 1), 480]} for t in self.ts[50:64]
        ]
        self.assertEqual(self.run_bank()["hits_s"], [])
        for row in self.track["samples"]:
            row["pixel"][0] = 550 + 150 * (row["time_s"] - 1)
        self.assertEqual(self.run_bank()["hits_s"], [1.0])
        for row in self.track["samples"]:
            row["pixel"][0] = 550 - 150 * (row["time_s"] - 1)
        self.pose["frames"] = [{} for _ in self.ts]
        self.assertEqual(self.run_bank()["hits_s"], [1.0])

    def test_reacquire_after_an_unrelated_ball_dies(self):
        self.approach()
        self.motion()
        self.old["hits_s"] = [0.2]
        self.track["samples"] = [
            {"time_s": t, "pixel": [550 - 150 * (t - 0.2), 480]} for t in self.ts[10:24]
        ]
        result = self.run_bank()
        self.assertEqual(result["hits_s"], [1.0])
        self.assertEqual(result["flight_rejections"][0]["time_s"], 0.2)

    def test_validate(self):
        for obj, k, bad in [
            (self.old, "hits_s", [1.0, 0.9]),
            (self.cache, "blobs", []),
            (self.pose, "id", "b"),
            (self.cache, "video_sha256", "b"),
            (self.pixels, "times", self.ts + 0.01),
            (self.pixels, "video_sha256", "b"),
        ]:
            with self.subTest(k=k):
                prior = obj[k]
                obj[k] = bad
                with self.assertRaises(ValueError):
                    self.run_bank()
                obj[k] = prior
