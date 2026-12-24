import importlib.util
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from snufspin.calibration import CourtMapping, Intrinsics
from test_court_calibration import camera_fixture, frame_fixture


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
