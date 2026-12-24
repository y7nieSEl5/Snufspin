import argparse
import importlib.util
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from snufspin.calibration import CourtMapping, Intrinsics
from test_court_calibration import camera_fixture, frame_fixture


class SolverOptionsTests(unittest.TestCase):
    def test_automatic_refinement_and_legacy_routes(self):
        from snufspin.court_commands import add_court_commands, solver_options

        parser = argparse.ArgumentParser()
        add_court_commands(parser.add_subparsers(dest="command"))

        def options(*flags):
            return solver_options(parser.parse_args(["calibrate-court", "clip.mp4", *flags]))

        self.assertEqual(options(), (True, True, True))
        self.assertEqual(options("--solver", "vp-segments"), (True, True, True))
        self.assertEqual(options("--no-refine-court"), (True, False, False))
        self.assertEqual(options("--no-paint-fallback"), (True, True, False))
        self.assertEqual(options("--intrinsics", "k.json"), (True, False, False))
        self.assertEqual(options("--intrinsics", "k.json", "--refine-court"), (True, True, True))
        self.assertEqual(options("--paint-fallback"), (False, False, True))
        for flags in [("--solver", "crossings"), ("--detector", "heatmap"), ("--landmarks", "points.json")]:
            self.assertEqual(options(*flags), (False, False, False))
        for flag in ("--net-tape", "--radial"):
            with self.assertRaisesRegex(ValueError, "require court refinement"):
                options("--no-refine-court", flag)


@unittest.skipUnless(importlib.util.find_spec("scipy"), "requires optional calibration dependencies")
class RefinementTests(unittest.TestCase):
    def test_polish_recovers_focal_and_uses_net_only_with_evidence(self):
        from snufspin.court_polish import NET, polish
        from snufspin.court_segments import TEMPLATE_XYZ, TEMPLATE_NAMES, fit_segment_pose

        true = camera_fixture()
        frame, _ = frame_fixture(true)
        K = true.intrinsics.K.copy()
        K[0, 0] = K[1, 1] = 760
        observed = dict(zip(TEMPLATE_NAMES, true.project(TEMPLATE_XYZ)))
        seed, _ = fit_segment_pose(CourtMapping.from_camera(true), observed, Intrinsics(K))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fixed, info = polish(seed, gray, net=True)
        np.testing.assert_array_equal(fixed.intrinsics.K, K)
        self.assertFalse(any(row["net"] for row in info["passes"]))
        for line in true.project(NET):
            cv2.line(gray, *np.rint(line).astype(np.int32), 255, 2, cv2.LINE_AA)
        refined, info = polish(seed, gray, up=true.R[:, 2], net=True)
        self.assertTrue(any(row["net"] for row in info["passes"]))
        self.assertLess(abs(refined.intrinsics.K[0, 0] - 800), 15)
        self.assertLess(np.linalg.norm(refined.center - true.center), np.linalg.norm(seed.center - true.center))

    def test_sideline_and_majority_gate(self):
        from snufspin.court_segments import TEMPLATE_XYZ, fit_court_segments

        true = camera_fixture((11.885, -16, 12))
        frame, _ = frame_fixture(true)
        lines = true.project(TEMPLATE_XYZ)
        for votes in (1, 2):
            frames = {i: frame if i < votes else np.zeros_like(frame) for i in range(3)}
            segments = {i: lines if i < votes else lines[:0] for i in frames}
            cal, info = fit_court_segments(frames, segments, {}, true.intrinsics, background=(frame, lines))
            json.dumps(info, allow_nan=False)
            if votes == 1:
                self.assertIsNone(cal)
                self.assertEqual(info["status"], "segment_pose_support_failed")
            else:
                self.assertIsNotNone(cal)
                # A painted court is invariant to rotating its labels by 180 degrees.
                flipped = [23.77, 10.97, 0] + true.center * [-1, -1, 1]
                self.assertLess(min(np.linalg.norm(cal.camera.center - c) for c in (true.center, flipped)), .1)

    def test_paint_fallback_recovers_pose_when_vp_search_is_empty(self):
        from snufspin.court_segments import TEMPLATE_XYZ, fit_court_segments

        camera = camera_fixture()
        frame, _ = frame_fixture(camera)
        frames = {0: frame, 1: frame}
        segments = dict.fromkeys(frames, camera.project(TEMPLATE_XYZ))
        with patch("snufspin.court_segments.best_vp_hypothesis", return_value=None):
            cal, info = fit_court_segments(frames, segments, {}, camera.intrinsics, paint_fallback=True)
        self.assertEqual(info["winning_frame"], "paint")
        np.testing.assert_allclose(cal.camera.center, camera.center, atol=1e-4)

    def test_radial_straightness(self):
        from snufspin.court_polish import refine_k1

        actual = camera_fixture(distortion=[-.09, 0, 0, 0]).intrinsics
        initial = Intrinsics(actual.K, [-.06, 0, 0, 0])
        image = np.zeros((720, 1280, 3), np.uint8)
        segments = np.array([[[80, y], [1200, y]] for y in (80, 150, 560, 630)], float)
        for a, b in segments:
            curve = actual.distort(np.linspace(a, b, 201))
            cv2.polylines(image, [np.rint(curve).astype(np.int32)], False, (255, 255, 255), 2, cv2.LINE_AA)
        rectified = cv2.undistort(image, initial.K, initial.distortion)
        result = refine_k1(rectified, segments, initial)
        self.assertLess(abs(result.distortion[0] + .09), .01)

    def test_cli_preserves_supplied_lens_in_original_pixels(self):
        import argparse
        import io
        import tempfile
        from pathlib import Path

        from snufspin.calibration import read_calibration
        from snufspin.court_commands import add_court_commands, run_court_command
        from snufspin.court_segments import TEMPLATE_XYZ
        from snufspin.video import Video

        camera = camera_fixture(distortion=[-.08, .01, .001, .002])
        ideal = camera_fixture()
        image, _ = frame_fixture(camera)
        parser = argparse.ArgumentParser()
        add_court_commands(parser.add_subparsers(dest="command"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "lens.json"
            path.write_text(json.dumps(dict(width=1280, height=720, **camera.intrinsics.to_dict())))
            video = Video(path, 1280, 720, (0., 1., 2.))
            args = parser.parse_args(["calibrate-court", str(path), "--refine-court", "--intrinsics", str(path)])
            with (patch("snufspin.letr.LETR") as model,
                  patch("snufspin.court_commands.read_sample_frames",
                        side_effect=lambda video, indexes: [(i, image) for i in indexes]),
                  patch("sys.stdout", new_callable=io.StringIO) as output):
                model.return_value.source = {"method": "test"}
                model.return_value.return_value = ideal.project(TEMPLATE_XYZ)
                run_court_command(video, args, parser)
                result = read_calibration(video, json.loads(output.getvalue()))
        np.testing.assert_array_equal(result.camera.intrinsics.K, camera.intrinsics.K)
        np.testing.assert_array_equal(result.camera.intrinsics.distortion, camera.intrinsics.distortion)
        np.testing.assert_allclose(result.mapping.project(TEMPLATE_XYZ[..., :2]),
                                   camera.project(TEMPLATE_XYZ), atol=2)

    def test_median_fallback_can_recover_without_learned_segments(self):
        from snufspin.court_segments import fit_court_segments

        true = camera_fixture()
        frame, _ = frame_fixture(true)
        empty = np.empty((0, 2, 2))
        frames = {0: frame, 1: frame}
        cal, info = fit_court_segments(frames, dict.fromkeys(frames, empty),
                                       {"camera_up": true.R[:, 2].tolist()}, true.intrinsics,
                                       background=(frame, empty), paint_fallback=True)
        self.assertEqual(info["winning_frame"], "median_paint")
        entry = info["frames"]["median_paint"]
        self.assertEqual(entry["joint_support_frames"], 0)
        self.assertEqual(entry["bidirectional_frames"], 2)
        self.assertLess(np.linalg.norm(cal.camera.center - true.center), .15)
        json.dumps(info, allow_nan=False)

    def test_independent_seed_needs_both_baselines_despite_service_box_support(self):
        from snufspin.court_paint import bidirectional_paint

        names = ("singles_low", "singles_high", "service_a", "service_b", "baseline_b")
        row = dict(supported=True, markings={n: dict(samples=100, support=.8) for n in names})
        self.assertTrue(bidirectional_paint(row))
        self.assertFalse(bidirectional_paint(row, both_baselines=True))
        row["markings"]["baseline_a"] = dict(samples=12, support=.5)
        self.assertTrue(bidirectional_paint(row, both_baselines=True))
        row["markings"]["singles_low"]["samples"] = 11
        self.assertFalse(bidirectional_paint(row))

    def test_refinement_requires_median_majority_gravity_and_physical_pose(self):
        from snufspin.court_segments import score_refinement, score_segment_pose

        camera = camera_fixture()
        image = cv2.cvtColor(frame_fixture(camera)[0], cv2.COLOR_BGR2GRAY)
        blank = np.zeros_like(image)
        up = camera.R[:, 2]
        wrong = camera.R[:, 1]
        for votes, median, direction, expected in [
            (2, image, up, True), (1, image, up, False), (3, blank, up, False),
            (3, image, wrong, False), (3, image, None, False),
        ]:
            gray = {i: image if i < votes else blank for i in range(3)}
            from snufspin.line_court import _prepare_segments
            empty = _prepare_segments(np.empty((0, 2, 2)), 1280, 720)
            entry = score_segment_pose(CourtMapping.from_camera(camera), dict.fromkeys(gray, empty), gray, 1280)
            score_refinement(camera, camera.intrinsics, direction, median, entry)
            self.assertEqual(entry["eligible"], expected)
        K = camera.intrinsics.K.copy()
        K[0, 0] *= 1.4
        score_refinement(camera, Intrinsics(K), up, image, entry)
        self.assertFalse(entry["physical_pose"])
        self.assertFalse(entry["eligible"])
        high = camera_fixture((-12, 13, 26))
        score_refinement(high, high.intrinsics, high.R[:, 2], image, entry)
        self.assertFalse(entry["physical_pose"])

    def test_paint_priority_and_strict_polish_improvement(self):
        from snufspin.court_segments import TEMPLATE_XYZ, fit_court_segments, pose_rank

        best_segments = dict(eligible=True, median_segment_score=6., paint_score=100.)
        best_paint = dict(eligible=True, median_segment_score=5., paint_score=110.)
        self.assertLess(pose_rank(best_segments), pose_rank(best_paint))
        best_segments["combined_paint_score"] = 150.
        best_paint["combined_paint_score"] = 165.
        self.assertLess(pose_rank(best_paint), pose_rank(best_segments))

        true = camera_fixture()
        image, _ = frame_fixture(true)
        lines = true.project(TEMPLATE_XYZ)
        frames = {0: image, 1: image}
        # A tied polish must be discarded even if the seed failed the physical gate.
        bad = camera_fixture((-12, 13, 26))
        with (patch("snufspin.court_segments.fit_segment_pose",
                    side_effect=lambda *args: (bad, {"endpoint_line_p90_px": 0.})),
              patch("snufspin.court_polish.polish", return_value=(true, {"passes": [1]})),
              patch("snufspin.court_segments.score_refinement",
                    side_effect=lambda c, k, up, bg, e, **kw: e.update(
                        combined_paint_score=100., eligible=c is true))):
            cal, info = fit_court_segments(frames, dict.fromkeys(frames, lines), {}, true.intrinsics,
                                           background=(image, lines))
        self.assertIsNone(cal)
        self.assertEqual(info["status"], "segment_pose_support_failed")
