import unittest

import numpy as np

from benchmarks.trajectory.caltennis.geometry import project
from benchmarks.trajectory.one_arc.fit import Contact, NET, shared, solve, trajectory
from benchmarks.trajectory.one_arc.replay import anchors, connected, player, swing


class OneArcTest(unittest.TestCase):
    def test_topspin_bends_down_in_both_directions(self):
        for direction in (-1, 1):
            def height(spin):
                return trajectory([0, 0, 2, direction*20, 0, 0, spin, 0], .2)(.2)[2]
            self.assertLess(height(120), height(0))
            self.assertLess(height(0), height(-120))

    def test_frozen_neighbor_only_with_short_support_gap(self):
        samples = [dict(time_s=t, position_m=[10*t, 4, 1]) for t in np.arange(31)/30]
        fit = dict(method="two_arc_ode", refined_bounce_s=.6, samples=samples)
        for t, end in [(-.04, False), (1.05, True)]:
            p, v = shared(fit, t, end)
            np.testing.assert_allclose(p, [10*t, 4, 1], atol=1e-6)
            np.testing.assert_allclose(v, [10, 0, 0], atol=1e-6)
        self.assertIsNone(shared(fit, 1.3, True))
        self.assertIsNone(shared(dict(fit, method="one_arc_spline"), 1., True))

    def test_net_plane_and_no_post_net_pixels(self):
        camera = dict(position_m=[-5, 5, 4], world_to_camera=[[0,-1,0],[0,0,-1],[1,0,0]],
                      principal_px=[960,544], focal_px=[1300,1300])
        state = [0, 5, 1.55, 23, 2, 0, 55, -20]
        path = trajectory(state, .5)
        state[0] = NET-path(.5)[0]
        path = trajectory(state, .5)
        times = np.linspace(.01, .49, 25)
        xyz = path(times)[:3].T
        obs = [dict(time_s=t, pixel=uv) for t, uv in zip(times, project(camera, xyz))]
        seed = dict(samples=[dict(time_s=t, position_m=p) for t,p in zip(times, xyz)],
                    neural_spin_rad_s=state[6:])
        fit = solve(camera, obs, seed, [Contact(0, tuple(state[:2])), Contact(.5, net=True)])
        self.assertIsNotNone(fit)
        np.testing.assert_allclose(fit(times), xyz, atol=.05)
        self.assertIsNone(solve(camera, obs, seed, [Contact(.3, net=True)]))
        with self.assertRaises(ValueError):
            Contact(.5, player=(1., 2.), net=True)

    def test_player_identity_and_contact_boundaries(self):
        a = dict(id="a", time_s=0., duration_s=.6, direction="incoming_to_far",
                 pose_side="near", contact_track_id="n")
        b = dict(id="b", time_s=.6, direction="incoming_to_near")
        p = dict(visible=True, position_source="ankles", edge_clipped=False, track_id="n", x_m=3., y_m=6.)
        poses = {"a": [(t, dict(near=[p, dict(p, track_id="other", x_m=9.)])) for t in (0, .04)]}
        self.assertEqual(player(a, poses), (3., 6.))
        for bad in (dict(p, edge_clipped=True), dict(p, position_source="box_bottom")):
            self.assertIsNone(player(a, {"a": [(0, dict(near=[bad])), (.04, dict(near=[p]))]}))
        self.assertTrue(connected(a, b))
        self.assertFalse(connected(a, dict(b, time_s=2.)))
        a["net_terminated"] = True
        self.assertFalse(connected(a, b))
        cs = list(anchors([a,b], 0, {}, poses, [dict(time_s=.02), dict(time_s=.56)]))
        self.assertEqual(len(cs), 2)
        self.assertTrue(cs[1].net)
        self.assertIsNone(cs[1].player)

    def test_receiver_requires_opponent_and_grounded_track(self):
        a = dict(id="a", time_s=0., duration_s=.6, direction="incoming_to_far")
        b = dict(id="b", time_s=.6, direction="incoming_to_near",
                 pose_side="far", contact_track_id="f")
        p = dict(visible=True, track_id="f", position_source="ankles",
                 edge_clipped=False, x_m=21., y_m=6.)
        poses = {"b": [(t, dict(far=[p])) for t in (-.04, 0.)]}
        fits = {"b": dict(method="one_arc_spline")}
        obs = [dict(time_s=.02), dict(time_s=.56)]
        contact, = anchors([a, b], 0, fits, poses, obs)
        self.assertEqual((contact.time, contact.player), (.6, (21., 6.)))
        b["direction"] = a["direction"]
        self.assertEqual(list(anchors([a, b], 0, fits, poses, obs)), [])

    def test_wrist_sweep_needs_both_sides_of_contact(self):
        event = dict(id="a", pose_side="near", contact_track_id="n")
        pose = dict(hand="right", track_id="n")
        fit = dict(classification=dict(pose=pose))
        def frame(t):
            joints = [(0, 50, 1.)]*17
            joints[10] = (0, 75 if t < 0 else 45, 1.)
            return t, dict(near=[dict(visible=True, track_id="n", keypoints=joints,
                                      box_xyxy_px=[0, 0, 50, 100])])
        frames = [frame(t) for t in (-.1, -.05, .05, .1)]
        self.assertEqual(swing(event, {"a": frames}, fit), [150, 100])
        self.assertIsNone(swing(event, {"a": frames[1:]}, fit))
        pose["overhead"] = True
        self.assertIsNone(swing(event, {"a": frames}, fit))

    def test_replay_uses_withheld_seed_and_keeps_source_unchanged(self):
        from unittest.mock import patch
        from benchmarks.trajectory.one_arc.replay import diagnostics
        event = dict(id="a", duration_s=.5, net_terminated=True, pose_side="near",
                     contact_track_id="n")
        obs = [dict(time_s=t) for t in np.arange(10)/20]
        shots = {"a": dict(input=dict(camera={}, detections=obs))}
        fits = {"a": dict(method="unresolved", candidate="a-1", samples=[])}
        poses = {"a": [(t, dict(near=[dict(visible=True, position_source="ankles", edge_clipped=False, track_id="n", x_m=1., y_m=4.)]))
                       for t in (0., .04)]}
        seed = dict(method="one_arc_spline", detected_bounce=None)
        with patch("benchmarks.trajectory.one_arc.replay.solve",
                   return_value=lambda t: np.column_stack([t*20, t*0+4, t*0+1])) as solver:
            row, = diagnostics([event], shots, fits, poses, {"a-1": seed})
        self.assertIs(solver.call_args.args[2], seed)
        self.assertEqual(row["players"], 1)
        self.assertTrue(row["net"])
        self.assertAlmostEqual(row["speed_kmh"], 72.)
        self.assertEqual(fits["a"]["samples"], [])
