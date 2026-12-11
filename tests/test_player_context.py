import json
import unittest

from snufspin.player_context import _foot_speeds, _wrist_peaks, player_context
from snufspin.players import _Slot, Observation
from snufspin.pose import Pose
from snufspin.tracking import BallPoint
from test_court_calibration import camera_fixture


class PlayerContextTests(unittest.TestCase):
    def setUp(self):
        self.times = [i / 50 for i in range(51)]
        self.near = []
        self.far = []
        a, b = _Slot("near-1"), _Slot("far-1")
        for t in self.times:
            pose = Pose([100, 100, 150, 200], .9, [[100 + 100 * t, 130, .9]] * 17)
            self.near.append(a.update(Observation(pose, (-1 + 2 * t, 5.), "ankles", False), t))
            self.far.append(b.update(None, t))
        self.report = dict(video_sha256="video", calibration_sha256="camera", width=1280, height=720,
                           mode="singles", camera_end="near", timestamps_s=self.times,
                           frames=[dict(near=[p], far=[q]) for p, q in zip(self.near, self.far)])

    def test_position_zones_and_normalized_motion(self):
        data = player_context(self.report, camera_fixture(), [BallPoint(25, 150, 130, "measured")])
        track = data["tracks"][0]
        self.assertAlmostEqual(track["median_speed_m_s"], 2)
        self.assertAlmostEqual(track["zone_seconds"]["behind_baseline"], .5)
        self.assertAlmostEqual(track["zone_seconds"]["service_to_baseline"], .5)
        row = data["samples"][0]["near"][0]
        self.assertAlmostEqual(row["wrist_peak_heights_s"], 1)
        self.assertEqual(row["wrist_proximity"], 1)
        self.assertEqual(row["box_proximity"], 1)
        self.assertIsNotNone(data["samples"][0]["ray_elevation_rad"])
        self.assertIsNone(data["tracks"][1]["median_speed_m_s"])
        json.dumps(data, allow_nan=False)

    def test_missing_player_does_not_remove_ball_or_encode_a_distant_wrist(self):
        self.near[25].update(visible=False, keypoints=None)
        points = [BallPoint(25, 1, 200, "measured"), BallPoint(5, 650, 500, "interpolated")]
        data = player_context(self.report, None, points)
        self.assertEqual(len(data["samples"]), 1)
        row = data["samples"][0]
        self.assertTrue(row["ball_near_border"])
        for slot in (row["near"][0], row["far"][0]):
            self.assertFalse(slot["visible"])
            self.assertIsNone(slot["wrist_proximity"])
            self.assertIsNone(slot["foot_speed_m_s"])

    def test_missing_joint_and_clipped_positions_do_not_create_motion_spikes(self):
        for i, p in enumerate(self.near):
            if i == 25:
                p.update(edge_clipped=True, x_m=10)
                p["keypoints"] = [[0, 0, 0]] * 17
            if i > 25:
                p["x_m"] += 4
                p["keypoints"] = [[250, 130, .8]] * 17
        speeds = _foot_speeds(self.times, self.near)
        peaks = _wrist_peaks(self.times, self.near)
        self.assertIsNone(speeds[25])
        self.assertIsNone(peaks[25])
        self.assertAlmostEqual(max(x for x in speeds if x is not None), 2)
        self.assertAlmostEqual(max(x for x in peaks if x is not None), 1)
        result = player_context(self.report, None)
        self.assertAlmostEqual(result["tracks"][0]["observed_s"], .96)
