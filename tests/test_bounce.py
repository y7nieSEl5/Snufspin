import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from snufspin.bounce import fit_bounce_flight, fit_flight_with_bounce, outgoing_evidence
from snufspin.calibration import Camera, Intrinsics
from snufspin.flight import fit_flight
from snufspin.tracking import BallPoint
from snufspin.video import Video


class BounceTests(unittest.TestCase):
    def setUp(self):
        self.video = Video(Path("synthetic.mp4"), 1920, 1080, tuple(i / 60 for i in range(67)))
        self.bounce_frame = 51
        self.marked_s = self.video.time_at(self.bounce_frame)
        self.bounce_s = self.marked_s + 0.007
        self.bounce_position = np.array([14., 4., 0.033])
        self.incoming = np.array([13., 2., -5.2])
        self.outgoing = np.array([8., 1., 2.6])
        center = np.array([-8., 11., 3.])
        forward = np.array([9., 5., 0.]) - center
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        R = np.vstack((right, np.cross(forward, right), forward))
        self.camera = Camera(Intrinsics([[1450, 0, 960], [0, 1450, 540], [0, 0, 1]]), R, -R @ center)
        frames = range(8, 61)
        self.truth = {frame: self.position(frame) for frame in frames}
        self.points = tuple(BallPoint(frame, *self.camera.project(self.truth[frame]), "measured") for frame in frames)

    def position(self, frame):
        t = self.video.time_at(frame) - self.bounce_s
        velocity = self.incoming if t < 0 else self.outgoing
        return self.bounce_position + t * velocity + 0.5 * t**2 * np.array([0., 0., -9.80665])

    def test_outgoing_evidence_excludes_jump_and_interpolation(self):
        points = tuple(replace(p, x_px=p.x_px + 100) if p.frame == 55 else
                       replace(p, provenance="interpolated") if p.frame == 57 else p for p in self.points)
        evidence = outgoing_evidence(self.video, points, self.bounce_frame)
        self.assertEqual(evidence.last_frame, 60)
        self.assertEqual([p.frame for p in evidence.observed], [52, 53, 54, 55, 56, 58, 59, 60])
        self.assertEqual([p.frame for p in evidence.usable], [52, 53, 54, 56, 58, 59, 60])

    def test_joint_fit_recovers_subframe_time_and_both_velocities(self):
        free = fit_bounce_flight(self.video, self.camera, self.points, 8, 50, self.bounce_frame)
        fixed = fit_bounce_flight(self.video, self.camera, self.points, 8, 50, self.bounce_frame, fixed_time=True)
        self.assertIsNotNone(free.track)
        self.assertIsNotNone(fixed.track)
        self.assertAlmostEqual(free.diagnostics["bounce_time_s"], self.bounce_s, places=7)
        self.assertEqual(fixed.diagnostics["bounce_time_s"], self.marked_s)
        self.assertEqual(free.diagnostics["incoming_fit_frames"], fixed.diagnostics["incoming_fit_frames"])
        self.assertEqual(free.diagnostics["outgoing_candidate_frames"], fixed.diagnostics["outgoing_candidate_frames"])
        np.testing.assert_allclose(free.diagnostics["bounce_position_m"], self.bounce_position, atol=1e-6)
        np.testing.assert_allclose(free.diagnostics["incoming_velocity_at_bounce_m_s"], self.incoming, atol=1e-6)
        np.testing.assert_allclose(free.diagnostics["outgoing_velocity_at_bounce_m_s"], self.outgoing, atol=1e-6)
        for point in free.track.samples:
            np.testing.assert_allclose((point.x_m, point.y_m, point.z_m), self.truth[point.frame], atol=1e-6)

    def test_missing_outgoing_uses_existing_airborne_track(self):
        points = tuple(p for p in self.points if p.frame <= self.bounce_frame)
        expected = fit_flight(self.video, self.camera, points, 8, 50)
        result = fit_flight_with_bounce(self.video, self.camera, points, 8, 50, self.bounce_frame)
        self.assertIsNotNone(expected.track)
        self.assertEqual(result.track, expected.track)
        self.assertTrue(result.diagnostics["used_fallback"])
        self.assertEqual(result.diagnostics["bounce_attempt"]["reason"], "insufficient_outgoing_evidence")


if __name__ == "__main__":
    unittest.main()
