import unittest

import numpy as np

from benchmarks.trajectory.export_wasb_shot import export
from snufspin.calibration import Camera, Intrinsics


class AutomaticBounceTests(unittest.TestCase):
    def setUp(self):
        center = np.array([0., -10., 3.])
        rotation = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
        intrinsics = Intrinsics([[1000., 0., 640.], [0., 1000., 360.], [0., 0., 1.]])
        self.camera = Camera(intrinsics, rotation, -rotation @ center)
        self.clock = np.cumsum([3., *([.016, .017, .018] * 21)])
        self.hit = 3
        self.time = self.clock - self.clock[self.hit]
        self.impact = .64
        self.calibration = dict(width=1280, height=720, frame_count=len(self.time), video_sha256="a",
                                camera=dict(K=intrinsics.K.tolist(), distortion=None,
                                            R=rotation.tolist(), t=self.camera.t.tolist()))

    def track(self, *, post_count=None, smooth=False, inferred=False):
        dt = self.time - self.impact
        z = .033 - 4. * dt - .5 * 9.80665 * dt**2
        if not smooth:
            z = z + 7.4 * np.maximum(0., dt)
        xyz = np.column_stack((1. + 3. * dt, 6. + 4. * dt, z))
        pixels = self.camera.project(xyz)
        points = []
        for i, (x, y) in enumerate(pixels):
            if self.time[i] < 0:
                continue
            provenance = "measured"
            if post_count is not None and i >= np.searchsorted(dt, 0) + post_count:
                if not inferred:
                    continue
                provenance = "interpolated"
            points.append(dict(frame=i, x_px=x, y_px=y, provenance=provenance))
        return dict(width=1280, height=720, frame_count=len(self.time), video_sha256="a",
                    timestamps_s=self.clock.tolist(), ball_track=points)

    def run_auto(self, track):
        return export(track, self.calibration, self.hit, len(self.clock) - 1, auto_bounce=True)

    def test_detects_between_frames_on_an_irregular_clock_and_splits_the_window(self):
        out = self.run_auto(self.track())
        t = out["bounce"]["time_s"]
        self.assertLess(abs(t - self.impact), .018)
        self.assertEqual(out["bounce_detection"]["status"], "observed")
        self.assertEqual(out["duration_s"], t)
        self.assertLess(out["detections"][-1]["time_s"], t)
        self.assertTrue(all(t < d["time_s"] <= t + .15 for d in out["outgoing_detections"]))
        self.assertGreaterEqual(len(out["outgoing_detections"]), 4)
        self.assertLessEqual(out["score_frames"][-1]["time_s"], t)

    def test_sparse_rebound_returns_only_airborne_points_and_predicted_landing(self):
        for n in range(3):
            with self.subTest(n=n):
                out = self.run_auto(self.track(post_count=n, inferred=True))
                self.assertNotIn("bounce", out)
                self.assertNotIn("outgoing_detections", out)
                self.assertLess(out["detections"][-1]["time_s"], self.impact)
                report = out["bounce_detection"]
                self.assertEqual(report["status"], "unconfirmed")
                self.assertAlmostEqual(report["predicted_landing"]["time_s"], self.impact, places=5)
                np.testing.assert_allclose(report["predicted_landing"]["xy_m"], [1., 6.], atol=.001)

    def test_smooth_flight_with_a_wrong_point_or_missing_track_has_no_observed_bounce(self):
        track = self.track(smooth=True)
        track["ball_track"][23]["y_px"] += 80.
        self.assertNotIn("bounce", self.run_auto(track))
        track["ball_track"].clear()
        out = self.run_auto(track)
        self.assertEqual(out["detections"], [])
        self.assertIsNone(out["bounce_detection"]["predicted_landing"])

    def test_gap_spanning_impact_keeps_the_incoming_prefix(self):
        track = self.track()
        track["ball_track"] = [p for p in track["ball_track"]
                               if abs(self.time[p["frame"]] - self.impact) > .10]
        result = self.run_auto(track)
        self.assertNotIn("bounce", result)
        self.assertLess(result["detections"][-1]["time_s"], self.impact - .10)

    def test_latched_track_does_not_form_a_bounce(self):
        track = self.track(smooth=True)
        for p in track["ball_track"][15:21]:
            p["x_px"] += 42
            p["y_px"] += 26
        self.assertEqual(self.run_auto(track)["bounce_detection"]["status"], "unconfirmed")

    def test_manual_and_unmarked_modes_preserve_existing_schema(self):
        track = self.track()
        frame = int(np.searchsorted(self.time, self.impact))
        manual = export(track, self.calibration, self.hit, frame, bounce_frame=frame)
        self.assertNotIn("bounce_detection", manual)
        self.assertEqual(manual["bounce"]["time_s"], self.time[frame])
        plain = export(track, self.calibration, self.hit, frame)
        self.assertNotIn("bounce_detection", plain)
        self.assertNotIn("bounce", plain)

    def test_long_rebound_export_requires_and_respects_exclusive_event_boundary(self):
        track = self.track()
        frame = int(np.searchsorted(self.time, self.impact))
        with self.assertRaisesRegex(ValueError, "exclusive"):
            export(track, self.calibration, self.hit, frame, bounce_frame=frame, rebound_window_ms=300)
        stop = frame + 14
        result = export(track, self.calibration, self.hit, frame, bounce_frame=frame,
                        rebound_window_ms=600, rebound_stop_frame=stop)
        self.assertGreater(result["outgoing_detections"][-1]["time_s"]-result["bounce"]["time_s"], .15)
        self.assertTrue(all(d["time_s"] < self.time[stop] for d in result["outgoing_detections"]))
