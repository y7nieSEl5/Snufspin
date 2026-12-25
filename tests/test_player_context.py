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
        self.report = dict(schema_version=1, video_sha256="video", calibration_sha256="camera", width=1280, height=720,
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

    def test_cropped_scale_restores_proximity_and_wrist_speed(self):
        # A 50 px box with a 100/3 px torso represents a 100 px player.
        point = BallPoint(25, 200, 130, "measured")
        expected = player_context(self.report, None, [point])["samples"][0]["near"][0]
        for p in self.near:
            p.update(edge_clipped=True, position_source="box_bottom", box_xyxy_px=[100, 100, 150, 150])
            for i in (5, 6, 11, 12):
                p["keypoints"][i] = [110 + (i % 2) * 20, 110 + (100 / 3 if i > 6 else 0), .9]
        actual = player_context(self.report, None, [point])["samples"][0]["near"][0]
        for key in ("wrist_proximity", "box_proximity", "wrist_peak_heights_s"):
            self.assertAlmostEqual(actual[key], expected[key])
        self.assertIsNone(actual["foot_speed_m_s"])
        self.assertIsNone(actual["x_normalized"])

    def test_clipped_scale_projection_and_degraded_pose(self):
        from snufspin.player_context import _height

        camera = camera_fixture()
        p = self.near[0]
        p.update(box_xyxy_px=[100, 100, 120, 130], edge_clipped=True)
        expected = camera.project([[p["x_m"], 5, 0], [p["x_m"], 5, 1.75]])
        import math
        self.assertAlmostEqual(_height(p, camera), math.dist(*expected))
        p["keypoints"][11] = [0, 0, .1]
        self.assertEqual(_height(p), 30)
        p["box_xyxy_px"][3] = 400
        self.assertEqual(_height(p, camera), 300)
        p.update(edge_clipped=False, box_xyxy_px=[100, 100, 120, 130])
        self.assertEqual(_height(p, camera), 30)

    def test_side_pool_matches_one_player_and_preserves_partner_swing(self):
        from snufspin.player_context import _pool_side

        a = dict(visible=True, edge_clipped=False, wrist_proximity=.9, box_proximity=.6,
                 wrist_peak_heights_s=2., foot_speed_m_s=1., x_normalized=.1, y_normalized=.3)
        b = dict(visible=True, edge_clipped=True, wrist_proximity=.2, box_proximity=.95,
                 wrist_peak_heights_s=7., foot_speed_m_s=None, x_normalized=None, y_normalized=None)
        pooled = _pool_side([a, b])
        self.assertEqual(pooled, _pool_side([b, a]))
        self.assertEqual(len(pooled), 9)
        self.assertTrue(pooled["any_clipped"])
        self.assertEqual(pooled["max_wrist_peak_heights_s"], 7.)
        for key in a.keys() - {"visible", "edge_clipped"}:
            self.assertEqual(pooled[key], a[key])
        a["wrist_proximity"] = b["wrist_proximity"] = None
        self.assertEqual(_pool_side([a, b])["wrist_peak_heights_s"], 7.)
        a["box_proximity"] = b["box_proximity"]
        self.assertEqual(_pool_side([a, b]), _pool_side([b, a]))
        self.assertEqual(_pool_side([a]), _pool_side([a, self.far[0]]))
        self.assertEqual(_pool_side([]), _pool_side(self.far[:2]))

    def test_context_supplies_named_fixed_width_fields_and_camera(self):
        point = BallPoint(25, 150, 130, "measured")
        camera = camera_fixture()
        data = player_context(self.report, camera, [point], rally_id="test")
        self.assertEqual(data["id"], "test")
        self.assertEqual(data["camera"]["world_to_camera"], camera.R.tolist())
        self.assertEqual(data["camera"]["image_size_px"], [1280, 720])
        row = data["samples"][0]
        self.assertTrue(row["players"]["near"]["any_visible"])
        self.assertFalse(row["players"]["far"]["any_visible"])
        self.assertIsNone(row["players"]["far"]["max_wrist_peak_heights_s"])
        self.assertIsNone(player_context(self.report, None)["camera"])
        distorted = camera_fixture(distortion=[.01, 0., 0., 0.])
        self.assertIsNone(player_context(self.report, distorted)["camera"])

    def test_uncertain_frames_do_not_contribute_to_individual_stats(self):
        for p in self.near[20:]:
            p['identity_uncertain'] = True
        result = player_context(self.report, None, [BallPoint(25, 150, 130, 'measured')])
        self.assertEqual(result['tracks'][0]['usable_position_frames'], 20)
        self.assertAlmostEqual(result['tracks'][0]['observed_s'], .38)
        slot = result['samples'][0]['near'][0]
        self.assertTrue(slot['identity_uncertain'])
        self.assertIsNone(slot['track_id'])
        self.assertIsNone(slot['foot_speed_m_s'])
