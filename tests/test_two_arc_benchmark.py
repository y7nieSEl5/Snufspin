import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import approx_fprime, least_squares

from benchmarks.trajectory.two_arc.launch_audit import target_outcome
from benchmarks.trajectory.two_arc.stage2_benchmark import group_errors
from benchmarks.trajectory.two_arc.fit import (
    BASIS, RADIUS, IncomingProblem, ReboundProblem, forward_rebound, integrate,
    BouncePolicy, local_rebound, rebound_heading_prior, rebound_velocity, select,
)


class TargetAuditTests(unittest.TestCase):
    def test_group_errors_separate_coverage_from_accuracy(self):
        fit = dict(mount="sideline", actual_stroke="volley", predicted_stroke="volley",
                   method="two_arc_ode", landing_m=0.08)
        miss = dict(mount="sideline", actual_stroke="lob", predicted_stroke="short",
                    method="one_arc_spline")
        stats = group_errors([fit, miss], lambda r: r["mount"])["sideline"]
        self.assertEqual((stats["cases"], stats["ode"], stats["stroke_correct"]), (2, 1, 1))
        self.assertEqual(stats["landing_m"], dict(n=1, median=0.08, p90=0.08))
        self.assertIsNone(stats["reported_rpm"]["median"])

    def test_service_and_singles_limits_from_either_end(self):
        for start, good, long, wide in [
            ([0., 4.], [17., 6.], [19., 6.], [17., 10.]),
            ([24., 7.], [6., 4.], [5., 4.], [6., 1.]),
        ]:
            self.assertEqual(target_outcome(start, good, True), "in")
            self.assertEqual(target_outcome(start, long, True), "long")
            self.assertEqual(target_outcome(start, long, False), "in")
            self.assertEqual(target_outcome(start, wide, False), "wide")
            self.assertEqual(target_outcome(start, [good[0], start[1]], True), "wrong_half")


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

    def test_rebound_frame_derivatives_and_direction(self):
        for before in ([21., 3., -7.], [-21., -3., -7.], [0., 21., -7.]):
            before = np.array(before)
            local = np.array([17., 2., 5.])
            after, incoming_jac, local_jac = rebound_velocity(before, local)
            self.assertTrue(forward_rebound(before, after))
            self.assertFalse(forward_rebound(before, -after))
            sideways = rebound_velocity(before, np.array([0., 17., 5.]))[0]
            self.assertFalse(forward_rebound(before, sideways))
            np.testing.assert_allclose(incoming_jac, approx_fprime(
                before, lambda v: rebound_velocity(v, local)[0], 1e-6), atol=1e-6)
            np.testing.assert_allclose(local_jac, approx_fprime(
                local, lambda v: rebound_velocity(before, v)[0], 1e-6), atol=1e-6)
        self.assertFalse(forward_rebound(np.array([0., 0., -7.]), np.array([17., 0., 5.])))

    def shared_problem(self, direction, reverse=False, jitter=False, sideways=2.4, window=.15, along_x=False):
        camera = dict(position_m=[0., -9., 3.], world_to_camera=[[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]],
                      focal_px=[900., 900.], principal_px=[960., 540.])
        if along_x:
            camera.update(position_m=[-9., 0., 3.], world_to_camera=[[0., 1., 0.], [0., 0., -1.], [1., 0., 0.]])
        contact = np.array([11., 5., RADIUS])
        before = np.array([20.*direction, 3.*direction, -6.])
        after = np.array([16.*direction, sideways*direction, 4.])
        if reverse:
            after[:2] *= -1
        span, bounce, drag = (0., .35), .35, .04504524528467302
        grid = np.linspace(*span, 60)
        positions = contact + integrate(before, grid-bounce, drag)
        controls = np.linalg.lstsq(BASIS(grid/span[1]), positions, rcond=None)[0]

        def project(p):
            q = (p-camera["position_m"]) @ np.array(camera["world_to_camera"]).T
            return q[..., :2] / q[..., 2:] * camera["focal_px"] + camera["principal_px"]

        times = np.linspace(0., .33, 21)
        row = dict(camera=camera, supported=dict(span=span, controls=controls),
                   detections=[dict(time_s=t, pixel=p) for t, p in zip(times, project(BASIS(times/span[1]) @ controls))],
                   confidence=np.ones(len(times)), spin_predicted=[0., 0.])
        mark = dict(time_s=bounce-.004 if jitter else bounce, sigma_s=.008 if jitter else 0.,
                    half_interval_s=.016 if jitter else 0.)
        calibration = dict(drag=drag, magnus=.0008209116728806724, magnus_rms=2.511892664909873)
        problem = IncomingProblem(row, mark, (calibration, 10., 1.328497718589004))
        times = bounce + np.arange(1, int(round(window*60))+1)/60
        selected = [dict(time_s=t, pixel=p, confidence=None)
                    for t, p in zip(times, project(contact + integrate(after, times-bounce, drag)))]
        return problem, ReboundProblem(camera, selected, drag), contact, after

    def test_shared_fit_preserves_forward_travel_in_both_directions(self):
        for direction in (1., -1.):
            for jitter in (False, True):
                with self.subTest(direction=direction, jitter=jitter):
                    problem, outgoing, contact, after = self.shared_problem(direction, jitter=jitter)
                    result = problem.shared(outgoing, contact[:2])
                    self.assertIsNotNone(result)
                    fit = result[0]
                    self.assertTrue(forward_rebound(fit.incoming.at(fit.time)[1], fit.rebound.velocity))
                    # Uncertain timing leaves depth/velocity ambiguity in this short arc.
                    self.assertLess(np.linalg.norm(fit.rebound.velocity-after), 2. if jitter else .3)

    def test_shared_fit_rejects_backward_evidence(self):
        for direction in (1., -1.):
            problem, outgoing, contact, _ = self.shared_problem(direction, reverse=True)
            self.assertIsNone(problem.shared(outgoing, contact[:2]))

    def test_shared_jacobian_includes_heading_and_time_changes(self):
        problem, outgoing, contact, _ = self.shared_problem(1., jitter=True)

        def checked_solve(fun, x0, *, jac, **kwargs):
            np.testing.assert_allclose(jac(x0), approx_fprime(x0, fun, 1e-7), atol=2e-3, rtol=2e-4)
            return least_squares(fun, x0, jac=jac, **kwargs)

        with patch("benchmarks.trajectory.two_arc.fit.least_squares", side_effect=checked_solve):
            self.assertIsNotNone(problem.shared(outgoing, contact[:2]))
            self.assertIsNotNone(problem.shared(outgoing, contact[:2], BouncePolicy(1., 8., True)))

    def test_relative_velocity_bounds_follow_current_incoming_velocity(self):
        parameters = np.array([.8, .3, .65])
        for before in (np.array([20., 3., -6.]), np.array([-20., -3., -6.])):
            local, jac, parameter_jac = local_rebound(before, parameters, True)
            np.testing.assert_allclose(jac, approx_fprime(
                before, lambda v: local_rebound(v, parameters, True)[0], 1e-6), atol=1e-6)
            np.testing.assert_allclose(parameter_jac, approx_fprime(
                parameters, lambda v: local_rebound(before, v, True)[0], 1e-6), atol=1e-6)
            h = np.linalg.norm(before[:2])
            self.assertAlmostEqual(local[0], .8*h)
            self.assertAlmostEqual(local[1], .3*(.35*h+1.5))
            self.assertAlmostEqual(local[2], .65*6.)

    def test_long_windows_extend_but_stop_at_event_or_track_break(self):
        observations = [dict(frame=i, time_s=i/60., pixel=[500.+8*i, 300.+.06*i*i],
                             provenance="measured", confidence=None) for i in range(1, 40)]
        for window in ("150", "300", "450", "600"):
            _, chosen = select(observations, 0., window, 1920)
            self.assertGreater(len(chosen), 0)
            self.assertAlmostEqual(chosen[-1]["time_s"], int(window)/1000.)
        _, chosen = select(observations, 0., "600", 1920, stop_time=.36)
        self.assertLess(chosen[-1]["time_s"], .36)
        broken = [d for d in observations if d["frame"] not in range(15, 24)]
        _, chosen = select(broken, 0., "600", 1920)
        self.assertLess(chosen[-1]["frame"], 15)

    def test_heading_prior_prefers_alignment_without_fixing_speed(self):
        for speed in (5., 20., 50.):
            self.assertEqual(rebound_heading_prior([speed, 0., 4.])[0], 0.)
        local = np.array([16., 5., 4.])
        residual, derivative = rebound_heading_prior(local)
        self.assertGreater(residual, 0.)
        np.testing.assert_allclose(derivative, approx_fprime(
            local, lambda v: rebound_heading_prior(v)[0], 1e-6), atol=1e-7)
        self.assertTrue(np.isfinite(rebound_heading_prior([0., 0., 0.])[1]).all())

    def test_rebound_observations_can_exceed_heading_prior_scale(self):
        for direction in (1., -1.):
            # Here the kick is transverse to the viewing ray, not hidden in camera depth.
            problem, outgoing, contact, _ = self.shared_problem(direction, sideways=10., window=.3, along_x=True)
            fit = problem.shared(outgoing, contact[:2])[0]
            before = fit.incoming.at(fit.time)[1][:2]
            after = fit.rebound.velocity[:2]
            angle = np.arctan2(before[0]*after[1]-before[1]*after[0], before @ after)
            self.assertGreater(angle, np.deg2rad(8.))

    def test_heading_prior_gently_reduces_turn_when_depth_is_ambiguous(self):
        problem, outgoing, contact, _ = self.shared_problem(1., jitter=True)
        fit = problem.shared(outgoing, contact[:2])[0]
        with patch("benchmarks.trajectory.two_arc.fit.REBOUND_HEADING_WEIGHT", 0.):
            unregularized = problem.shared(outgoing, contact[:2])[0]

        def turn(f):
            before = f.incoming.at(f.time)[1][:2]
            after = f.rebound.velocity[:2]
            return abs(np.arctan2(before[0]*after[1]-before[1]*after[0], before @ after))

        self.assertLess(turn(fit), turn(unregularized))


if __name__ == "__main__":
    unittest.main()
