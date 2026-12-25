from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from snufspin.calibration import Calibration, CourtMapping
from snufspin.players import locate, player_report, read_players, side
from snufspin.pose import Pose, distant_crop
from snufspin.video import Video
from test_court_calibration import camera_fixture


def person(x, y, confidence=.9):
    # Simple 20px/m fixture. Increase image x along the lateral axis.
    u, v = 100 + 20 * y, 650 - 20 * x
    return Pose([u - 10, v - 75, u + 10, v], confidence, [[u, v, .8]] * 17)


class PlayerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "video"
        path.write_bytes(b"clip")
        self.video = Video(path, 1280, 720, (0., .03, .07, .12))
        self.cal = Calibration(CourtMapping([[0, 20, 100], [-20, 0, 650], [0, 0, 1]]), {})

    def report(self, people, mode="singles"):
        result = player_report(self.video, self.cal, "abc", mode, people, {})
        return json.loads(json.dumps(result, allow_nan=False))

    def test_metric_filter_retains_baseline_runoff_and_rejects_adjacent_court(self):
        self.assertEqual(side(11.885), "far")
        self.assertIsNone(locate(self.video, self.cal, person(6, 14)))
        self.assertIsNone(locate(self.video, self.cal, person(29, 5)))
        clip = [[person(-1, 5), person(24, 7), person(9, -3, .99)]] * 4
        frame = self.report(clip)["frames"][0]
        self.assertAlmostEqual(frame["near"][0]["x_m"], -1)
        self.assertAlmostEqual(frame["far"][0]["y_m"], 7)
        self.assertEqual(len(frame["near"]), 1)

    def test_ankle_height_and_reversed_camera(self):
        camera = camera_fixture((30, 5, 2), [-.03, .01, .001, -.001, 0])
        cal = Calibration(CourtMapping.from_camera(camera), {}, camera)
        u, v = camera.project([0, 5, .09]).tolist()
        pose = Pose([u - 10, v - 40, u + 10, v + 2], .9, [[u, v, .8]] * 17)
        result = player_report(self.video, cal, "abc", "singles", [[pose]] * 4, {})
        p = result["frames"][0]["near"][0]
        self.assertEqual(result["camera_end"], "far")
        np.testing.assert_allclose([p["x_m"], p["y_m"]], [0, 5], atol=1e-6)
        self.assertIsNotNone(distant_crop(self.video, camera))

    def test_bottom_crop_and_weak_ankle_use_flagged_box(self):
        pose = person(-3.5, 5)
        obs = locate(self.video, self.cal, pose)
        self.assertTrue(obs.edge_clipped)
        self.assertEqual(obs.position_source, "box_bottom")
        pose = person(6, 7)
        pose.keypoints[15] = [400, 300, .01]
        obs = locate(self.video, self.cal, pose)
        self.assertFalse(obs.edge_clipped)
        self.assertEqual(obs.position_source, "box_bottom")
        np.testing.assert_allclose(obs.xy, [6, 7])

    def test_bottom_crop_uses_confident_hips_in_calibrated_plane(self):
        from snufspin.player_context import _grounded

        camera = camera_fixture((30, 5, 2), [-.03, .01, .001, -.001, 0])
        cal = Calibration(CourtMapping.from_camera(camera), {}, camera)
        u, v = camera.project([28, 5, .95])
        pose = Pose([u - 20, v - 80, u + 20, 720], .9, [[float(u), float(v), .5]] * 17)
        obs = locate(self.video, cal, pose)
        self.assertTrue(obs.edge_clipped)
        self.assertEqual(obs.position_source, "hips")
        np.testing.assert_allclose(obs.xy, [28, 5], atol=1e-6)
        fallback = replace(pose, keypoints=[[float(u), float(v), .49]] * 17)
        box = locate(self.video, cal, fallback)
        self.assertEqual(box.position_source, "box_bottom")
        self.assertGreater(abs(box.xy[0] - obs.xy[0]), .4)
        report = json.loads(json.dumps(player_report(self.video, cal, "abc", "singles", [[pose]] * 4, {})))
        frames = read_players(self.video, report, "abc")
        self.assertFalse(_grounded(frames[0]["far"][0]))

    def test_hip_projection_does_not_rescue_an_outside_player(self):
        camera = camera_fixture((34, 5, 2))
        cal = Calibration(CourtMapping.from_camera(camera), {}, camera)
        u, v = camera.project([29, 5, .95]).tolist()
        pose = Pose([u - 20, v - 80, u + 20, 720], .9, [[u, v, .9]] * 17)
        self.assertIsNone(locate(self.video, cal, pose))

    def test_legacy_and_asymmetric_player_counts(self):
        report = self.report([[person(6, 5)]] * 4)
        legacy = {k: v for k, v in report.items() if k != "slot_counts"}
        read_players(self.video, dict(legacy, schema_version=1), "abc")
        clip = [[person(6, 5), person(19, 2), person(20, 8)]] * 4
        report = player_report(self.video, self.cal, "abc", "custom", clip, {},
                               slot_counts={"near": 1, "far": 2})
        frames = read_players(self.video, json.loads(json.dumps(report)), "abc")
        self.assertEqual([len(frames[0][s]) for s in ("near", "far")], [1, 2])
        from snufspin.player_context import player_context

        self.assertEqual(len(player_context(report, None)["tracks"]), 3)

    def test_auto_keeps_sustained_pairs_and_prunes_brief_visitors(self):
        self.video = replace(self.video, timestamps_s=tuple(i / 30 for i in range(100)))
        near, far, partner = person(6, 3), person(20, 4), person(20, 8)
        for extra, expected in [(0, 1), (4, 1), (5, 2), (100, 2)]:
            with self.subTest(extra=extra):
                clip = [[near, far] + ([partner] if i < extra else []) for i in range(100)]
                report = self.report(clip, "auto")
                self.assertEqual(report["slot_counts"], {"near": 1, "far": expected})
                frames = read_players(self.video, report, "abc")
                self.assertTrue(all(f["far"][0]["visible"] for f in frames))
                self.assertTrue(all(f["far"][0]["y_m"] == 4 for f in frames))

    def test_doubles_track_order_survives_occlusion_and_score_reversal(self):
        a, b = person(6, 2), person(6, 9)
        result = self.report([[a, b], [b, person(6, 2, .5)], [b], [b, a]], "doubles")
        frames = read_players(self.video, result, "abc")
        self.assertEqual([f["near"][0]["visible"] for f in frames], [True, True, False, True])
        self.assertIsNone(frames[2]["near"][0]["keypoints"])
        self.assertAlmostEqual(frames[-1]["near"][0]["y_m"], 2)
        self.assertTrue(all(f["near"][1]["track_id"] == "near-2" for f in frames))
        self.assertFalse(any(p["visible"] for f in frames for p in f["far"]))

    def test_no_teleport_to_another_person_during_short_miss(self):
        frames = self.report([[person(5, 2)], [], [person(6, 10)], [person(5, 3)]])["frames"]
        self.assertFalse(frames[2]["near"][0]["visible"])
        self.assertTrue(frames[3]["near"][0]["visible"])

    def test_sidecar_rejects_wrong_input_and_malformed_slots(self):
        with self.assertRaises(ValueError):
            self.report([[]] * 3)
        report = self.report([[person(6, 3)]] * 4)
        with self.assertRaisesRegex(ValueError, "calibration"):
            read_players(self.video, report, "xyz")
        for field, invalid in (("timestamps_s", [0., .04, .07, .12]), ("video_sha256", "")):
            with self.assertRaises(ValueError):
                read_players(self.video, {**report, field: invalid}, "abc")
        for changes in (dict(visible=False), dict(keypoints=[]), dict(x_m=20), dict(track_id="far-1")):
            row = report["frames"][0]["near"][0]
            report["frames"][0]["near"][0] = {**row, **changes}
            with self.assertRaises(ValueError):
                read_players(self.video, report, "abc")
            report["frames"][0]["near"][0] = row

    def test_shirt_color_keeps_slots_when_doubles_partners_cross(self):
        red = (0., 0., .8)
        black = (.1, .1, .1)
        clip = [[replace(person(5, a), shirt=black), replace(person(5, b), shirt=red)]
                for a, b in [(4, 6), (4.6, 5.4), (5.3, 4.7), (6, 4)]]
        frames = self.report(clip, "doubles")["frames"]
        self.assertAlmostEqual(frames[-1]["near"][0]["y_m"], 6)
        self.assertNotIn("shirt", frames[-1]["near"][0])

    def test_long_gap_reacquires_same_sideline_even_with_similar_shirts(self):
        self.video = replace(self.video, timestamps_s=(0., .1, 2., 2.1))
        a = replace(person(5, 1), shirt=(.2, .2, .2))
        b = replace(person(5, 10), shirt=(.2, .2, .2))
        back = replace(a, shirt=(.3, .3, .3))
        frames = self.report([[a, b], [], [back], [b, back]], "doubles")["frames"]
        self.assertTrue(frames[2]["near"][0]["visible"])
        self.assertFalse(frames[2]["near"][1]["visible"])
        self.assertEqual(frames[3]["near"][1]["y_m"], 10)

    def test_review_draws_visible_players_without_modifying_source(self):
        from snufspin.player_review import player_overlay

        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame = self.report([[person(4, 5), person(18, 2)]] * 4, "doubles")["frames"][1]
        preview = player_overlay(image, frame, .03, "far")
        self.assertEqual(preview.shape[0], image.shape[0])
        self.assertGreater(preview.shape[1], 1280)
        self.assertTrue(preview[:, :1280].any())
        self.assertTrue(preview[:, 1280:].any())
        self.assertFalse(image.any())

    def test_same_shirt_doubles_split(self):
        self.video = replace(self.video, timestamps_s=tuple(i/10 for i in range(7)))
        for identical in (True, False):
            def kit(y, shade):
                return replace(person(5, y), shirt=(.3,)*3,
                               kit=(None, (.2 if identical else shade,)*3, None))

            clip = [[kit(a, .2), kit(10-a, .9)] for a in [3, 3.5, 4, 4.8, 6, 6.5, 7]]
            report = self.report(clip, "doubles")
            self.assertNotIn('_appearance', json.dumps(report))
            frames = read_players(self.video, report, 'abc')
            self.assertFalse(frames[0]['near'][0]['identity_uncertain'])
            self.assertTrue(frames[3]['near'][0]['identity_uncertain'])
            for frame in frames[4:]:
                self.assertEqual([p['identity_uncertain'] for p in frame['near']], [identical]*2)
            if not identical:
                self.assertEqual(frames[-1]['near'][0]['y_m'], 7)

    def test_lower_body_samples_and_grip(self):
        from snufspin.pose import with_shirt

        im = np.zeros((720, 1280, 3), dtype=np.uint8)
        im[510:530] = 255
        im[545:565] = 128
        pose = person(5, 2)
        pose.keypoints[11:15] = [[140, y, .9] for y in (515, 515, 531, 531)]
        shorts, shoes, grip = with_shirt(im, pose).kit
        self.assertAlmostEqual(shorts[0], 1)
        self.assertAlmostEqual(shoes[0], 128/255)
        self.assertIsNotNone(grip)
