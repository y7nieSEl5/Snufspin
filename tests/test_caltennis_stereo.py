import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.trajectory.caltennis.alignment import interpolate, measure_offset, robust_clock
from benchmarks.trajectory.caltennis.geometry import (
    SEGMENTS, calibration, check_frames, near_corner, project, triangulate,
)
from benchmarks.trajectory.caltennis.reference import segments
from benchmarks.trajectory.caltennis.score import score_view, summarize
from benchmarks.trajectory.caltennis.sessions import SESSIONS, SURVEY


def camera(y):
    center = np.array([-6.2, y, 1.7])
    forward = np.array([7.5, 5.485, 0.]) - center
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    return dict(position_m=center, world_to_camera=np.array([right, np.cross(forward, right), forward]),
                focal_px=np.array([1700., 1700.]), principal_px=[960., 540.])


class StereoTests(unittest.TestCase):
    def test_airborne_forecast_counts_as_coverage_without_a_landing_label(self):
        t = np.arange(8) / 60
        xyz = np.column_stack((5 + 12 * t, 4 + t, 1 - 2 * t))
        c = camera(-3.3)
        obs = dict(camera=c, detections=[dict(time_s=s, pixel=p) for s, p in zip(t, project(c, xyz))])
        ref = dict(day="06", time_s=t, xyz_m=xyz, incoming=len(t))
        pred = dict(id="shot-W", method="one_arc_spline", reason="no_bounce_detected",
                    detected_bounce=None, confidence=[1.] * len(t), spin=dict(status="abstain"),
                    samples=[], landing_m=[9., 4., 0.033])
        forecast = score_view(ref, obs, pred, None)
        abstention = score_view(ref, obs, dict(pred, id="shot-E", landing_m=None), None)
        report = summarize([forecast, abstention])
        self.assertEqual(report["landing_reports"], 1)
        self.assertNotIn("landing_error_m", report)

    def test_orientation_recovery_and_mount_change(self):
        for y in (-3.3, 14.27):
            true = camera(y)
            gray = np.full((1080, 1920), 95, np.uint8)
            for a, b in np.rint(project(true, SEGMENTS)).astype(int):
                cv2.line(gray, a, b, 235, 3, cv2.LINE_AA)
            # A bad published orientation and a brighter band above the court.
            cv2.line(gray, (0, 300), (1919, 330), 255, 6)
            rotation = Rotation.from_rotvec([0.06, 0.15, -0.03]).as_matrix()
            raw = dict(C=true["position_m"], K=[[1700.]], R_w2c=rotation @ true["world_to_camera"])
            fitted, error, _, _ = calibration([gray], raw, "synthetic")
            self.assertLess(error, 1.5)
            corners = check_frames({0: gray}, raw, fitted)[0]
            self.assertGreater(corners["nominal_px"], 150)
            self.assertLess(corners["fitted_px"], 4)
            with self.assertRaises(ValueError):
                check_frames({0: np.roll(gray, 55, axis=1)}, raw, fitted)

    def test_blank_frame_cannot_supply_calibration(self):
        with self.assertRaises(ValueError):
            near_corner(np.zeros((1080, 1920), np.uint8), 1)

    def test_subframe_alignment_and_stereo(self):
        cameras = [camera(y) for y in (14.27, -3.3)]
        t = np.arange(80) / 60
        xyz = np.column_stack((2 + 14 * t, 3 + t, 1 + 3 * t - 2 * t**2))
        a, b = (project(c, xyz) for c in cameras)
        offset, _, _ = measure_offset(cameras, np.column_stack((t, a)),
                                      np.column_stack((t + 0.0234, b)), 0., 0.10)
        self.assertAlmostEqual(offset, 0.0234, delta=0.0001)
        points, angles, error = triangulate(cameras, a, b)
        np.testing.assert_allclose(points, xyz, atol=1e-8)
        self.assertTrue((angles > 27).all())
        self.assertLess(error.max(), 1e-8)

    def test_clock_outlier_and_missing_frames(self):
        t = np.arange(15) * 40.
        offsets = 26.5 + 0.00099 * t
        offsets[4] += 0.13
        result = robust_clock(np.column_stack((t, offsets, np.ones_like(t))))
        np.testing.assert_allclose(result, [26.5, 0.00099], atol=1e-9)
        track = np.array([[0., 100., 50.], [0.016, 120., 50.], [0.090, 130., 60.]])
        pixels = interpolate(track, np.array([0.008, 0.040, 0.120]))
        np.testing.assert_allclose(pixels[0], [110., 50.])
        self.assertTrue(np.isnan(pixels[1:]).all())

    def test_stereo_contact_needs_two_supported_arcs(self):
        t = np.arange(-26, 15) / 60
        velocity = np.where(t[:, None] < 0., [17., 1., -5.], [11., 0.5, 3.])
        xyz = [18., 4., 0.033] + velocity * t[:, None] - np.outer(t**2, [0., 0., 4.903325])
        samples = np.column_stack((t + 1., xyz))
        (params, pre, post), = segments(samples)
        np.testing.assert_allclose(params[:4], [1., 18., 4., 0.033], atol=0.0001)
        self.assertGreater(len(pre), 15)
        self.assertGreater(len(post), 8)
        self.assertEqual(list(segments(samples[t <= 0.])), [])

    def test_frozen_survey_and_disjoint_windows(self):
        self.assertEqual(SESSIONS["09"][0], "validation")
        for day, (_, _, windows) in SESSIONS.items():
            self.assertTrue(set(SURVEY[day]).issubset(windows))
            self.assertTrue(np.all(np.diff(windows) >= 90))
