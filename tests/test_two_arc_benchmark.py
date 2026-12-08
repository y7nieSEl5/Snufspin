import unittest

import numpy as np
from scipy.optimize import approx_fprime

from benchmarks.trajectory.two_arc.fit import ReboundProblem


class ReboundBenchmarkTests(unittest.TestCase):
    def setUp(self):
        rotation = [[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]
        camera = dict(position_m=[0., -9., 3.], world_to_camera=rotation,
                      focal_px=[900., 900.], principal_px=[960., 540.])
        detections = [dict(time_s=t, pixel=[0., 0.], confidence=None)
                      for t in np.arange(1, 10) * (1001 / 60000)]
        self.params = np.array([11., 5., 15., 1., 3.5, .004])
        simulated = ReboundProblem(camera, detections, .045)
        for detection, px in zip(detections, simulated.prediction(self.params)[2]):
            detection["pixel"] = px
        self.problem = ReboundProblem(camera, detections, .045)

    def test_pixel_and_timing_jacobian_preserves_residual_order(self):
        trial = self.params + [.15, -.3, 1., -.5, .2, -.002]
        finite = approx_fprime(trial, self.problem.residual, epsilon=1e-7)
        np.testing.assert_allclose(self.problem.jacobian(trial), finite, atol=1e-4, rtol=1e-4)

    def test_exact_time_outgoing_fit_recovers_landing_and_velocity(self):
        fit = self.problem.fit(self.params[:2] + [.2, -.2], self.params[5], movable_xy=True)
        self.assertIsNotNone(fit)
        np.testing.assert_allclose(fit.xy, self.params[:2], atol=1e-5)
        np.testing.assert_allclose(fit.velocity, self.params[2:5], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
