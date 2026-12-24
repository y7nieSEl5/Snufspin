import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.trajectory.caltennis.alignment import (
    interpolate, measure_offset, retime, robust_clock, source_clock,
)
from benchmarks.trajectory.caltennis.geometry import (
    HALF_SEGMENTS, HIDDEN_LINES, LINES, SEGMENTS, calibration, check_frames, near_corner,
    half_turn_camera, project, sideline_calibration, triangulate,
)
from benchmarks.trajectory.caltennis.reference import segments
from benchmarks.trajectory.caltennis.prepare import truncated_pair
from benchmarks.trajectory.caltennis.score import score_view, summarize
from benchmarks.trajectory.caltennis.sessions import BLIND, HOLDOUT, SESSIONS, SIDELINE, SURVEY


def camera(y):
    center = np.array([-6.2, y, 1.7])
    forward = np.array([7.5, 5.485, 0.]) - center
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    return dict(position_m=center, world_to_camera=np.array([right, np.cross(forward, right), forward]),
                focal_px=np.array([1700., 1700.]), principal_px=[960., 540.])


class StereoTests(unittest.TestCase):
    def test_forecast_replay_keeps_contact_out_of_inputs(self):
        ts = np.arange(20) / 60
        track = dict(detections=[dict(time_s=float(t)) for t in ts],
                     score_frames=[dict(frame=i, time_s=float(t)) for i, t in enumerate(ts)])
        rows = [dict(id="shot-" + s, input=track) for s in "WE"]
        ref = dict(bounce_s=0.3, time_s=ts, xyz_m=np.zeros((20, 3)), contact_m=[1., 2., 0.033],
                   ray_angle_deg=ts, reprojection_px=ts)
        inputs, target = truncated_pair(rows, ref)
        self.assertNotIn("bounce_s", target)
        self.assertEqual(target["forecast_contact_m"], ref["contact_m"])
        self.assertEqual(len(track["detections"]), len(ts))
        for row in inputs:
            obs = row["input"]
            self.assertEqual(set(obs), {"detections", "score_frames", "duration_s"})
            self.assertLessEqual(obs["duration_s"], 0.2)
            self.assertLessEqual(obs["score_frames"][-1]["time_s"], 0.2)
            self.assertEqual(len(obs["score_frames"]), target["incoming"])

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
        direction = xyz - c["position_m"]
        shifted = xyz + direction / np.linalg.norm(direction, axis=1, keepdims=True)
        pred["samples"] = [dict(time_s=s, position_m=p) for s, p in zip(t, shifted)]
        self.assertAlmostEqual(score_view(ref, obs, pred, None)["incoming_depth_bias_m"], 1.)

    def test_half_court_survey_reserves_service_t(self):
        for y, line in ((0.66, "doubles"), (0.88, "singles")):
            with self.subTest(line=line):
                self.check_half_court_survey(y, line)

    def check_half_court_survey(self, y, line):
        center = np.array([11., -3.4, 1.68])
        forward = np.array([-0.75, y, -0.02])
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0., 0., 1.])
        right /= np.linalg.norm(right)
        rotation = np.array([right, np.cross(forward, right), forward])
        c = dict(position_m=center, world_to_camera=rotation, focal_px=[1650., 1650.],
                 principal_px=[960., 540.])
        gray = np.full((1080, 1920), 95, np.uint8)
        for name, (a, b) in zip(LINES, np.rint(project(c, HALF_SEGMENTS)).astype(int)):
            if name not in HIDDEN_LINES:
                cv2.line(gray, a, b, 235, 3, cv2.LINE_AA)
        raw = dict(C=center, R_w2c=rotation, K=[[1650.]])
        _, error, point, checks = sideline_calibration({0: gray}, raw, "test")
        self.assertLess(error, 1.)
        self.assertEqual(checks[0]["baseline_line"], line)
        self.assertLess(checks[0]["fitted_px"], 3.)
        self.assertLess(np.linalg.norm(point - project(c, np.array([5.485, 5.485, 0.]))), 3.)
        flipped = half_turn_camera(c)
        back = dict(raw, C=flipped["position_m"], R_w2c=flipped["world_to_camera"])
        fitted, _, other_point, _ = sideline_calibration({0: gray}, back, "test")
        np.testing.assert_allclose(point, other_point, atol=0.01)
        self.assertGreater(fitted["world_to_camera"][2, 0], 0.)
        self.assertLess(np.linalg.norm(other_point - project(fitted, np.array([18.285, 5.485, 0.]))), 3.)
        gray[round(point[1])-115:round(point[1])+115, round(point[0])-115:round(point[0])+115] = 95
        with self.assertRaises(ValueError):
            sideline_calibration({0: gray}, raw, "test")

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

    def test_sidecar_timing_deduplicates_but_does_not_fill_gaps(self):
        n = 3600
        track = np.column_stack((np.arange(n) / 59.97, np.ones((n, 2))))
        for delta in (-2, 2):
            original = np.linspace(0, (n - 1) / 60., n + delta)
            times, info = source_clock(original, n, 59.97)
            self.assertEqual(info["source_hz"], 60.)
            self.assertEqual(info["phase_frames"], -0.6 if delta > 0 else 0.)
            aligned = retime(track, times, 59.97)
            self.assertTrue(np.all(np.diff(aligned[:, 0]) > 0))
            self.assertTrue(np.isin(aligned[:, 0], original).all())
            if delta < 0:
                self.assertEqual(len(aligned), len(original))
            else:
                self.assertGreater(np.diff(aligned[:, 0]).max(), 0.03)
        with self.assertRaises(ValueError):
            source_clock(np.arange(100) / 60, n, 59.97)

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
        self.assertFalse(HOLDOUT.keys() & SESSIONS.keys())
        self.assertFalse(BLIND.keys() & (HOLDOUT.keys() | SESSIONS.keys()))
        self.assertEqual(SIDELINE.keys(), HOLDOUT.keys() | BLIND.keys())
        for day, (split, offset, windows) in (HOLDOUT | BLIND).items():
            self.assertEqual(split, "blind" if day in BLIND else "holdout")
            self.assertGreaterEqual(min(windows) + offset, 0)
            self.assertTrue(np.all(np.diff(windows) >= 90))
        self.assertEqual(SESSIONS["09"][0], "validation")
        for day, (_, _, windows) in SESSIONS.items():
            self.assertTrue(set(SURVEY[day]).issubset(windows))
            self.assertTrue(np.all(np.diff(windows) >= 90))
