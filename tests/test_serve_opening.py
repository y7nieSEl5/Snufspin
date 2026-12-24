import unittest
from unittest.mock import patch

import numpy as np

from snufspin.court import LENGTH
from snufspin.serve_opening import confirmed, proposals, toss


class ServeOpeningTest(unittest.TestCase):
    def test_promote_only_live_openers_and_reset_after_net(self):
        scores = dict(hit_peaks=[(.85, .65), (2, .89), (3, .71), (4, .68), (8, .8), (10, .64)],
                      hit_live=[(.85, .9), (3, .98), (4, .99), (8, .899), (10, 1)])
        promoted = [t for t, d in proposals([2], scores, [3.3]) if "live" in d]
        self.assertEqual(promoted, [.85, 4])
        del scores["hit_live"]
        self.assertFalse(any("live" in d for t, d in proposals([2], scores, [3.3])))

    def test_reanchor_only_within_same_opening_window(self):
        scores = dict(hit_peaks=[(14.65, .93), (15.2, .4), (15.733, .33), (16.5, .4),
                                 (17.05, .99), (18., .3)])
        hits = [14.65, 17.05]
        self.assertEqual(list(proposals(hits, scores, [])), [(15.733, dict(toss_s=14.65, peak=.33))])
        self.assertEqual([t for t, _ in proposals(hits, scores, [15.4])], [18.])

    def test_toss_requires_slow_rise_and_high_turn(self):
        camera = dict(position_m=[-5, 5, 4], principal_px=[960,544], focal_px=[1200,1200],
                      world_to_camera=[[0,-1,0],[0,0,-1],[1,0,0]])

        def check(v, end, z=1.2):
            pts = [dict(time_s=t, pixel=[960, 544+240*(4-z-v*t+4.9*t*t)])
                   for t in np.linspace(0, end, 45)]
            return toss(camera, pts, 0, end, 0.)

        self.assertTrue(check(6., 1.))
        self.assertFalse(check(4., .8))
        self.assertFalse(check(10., 1.3))
        self.assertFalse(check(8., .7))

    @patch("snufspin.serve_opening.pose_evidence")
    def test_flight_or_prompt_net_with_posture(self, pose):
        event = dict(pose_side="near", opening_check={}, duration_s=.4)
        pose.return_value = dict(x_m=.4, overhead=True)
        fit = dict(speed_kmh=50, samples=[dict(time_s=t/10, position_m=[3*t, 5, 2.5])
                                          for t in range(6)])
        self.assertTrue(confirmed(event, {}, fit, []))
        self.assertFalse(confirmed(event, {}, dict(fit, speed_kmh=49.99), []))
        self.assertFalse(confirmed(event, {}, {}, []))
        event.update(net_terminated=True, duration_s=17.1-16.)
        self.assertTrue(confirmed(event, {}, {}, []))
        self.assertFalse(confirmed(dict(event, duration_s=1.101), {}, {}, []))
        pose.return_value["overhead"] = False
        self.assertFalse(confirmed(event, {}, fit, []))

    @patch("snufspin.serve_opening.pose_evidence")
    def test_only_far_behind_baseline_gets_extra_room(self, pose):
        event = dict(opening_check={}, net_terminated=True, duration_s=.98)
        for side, x, expected in [
            ("far", LENGTH+3.63, True), ("far", LENGTH+4, True),
            ("far", LENGTH+4.01, False), ("far", LENGTH-2.21, False),
            ("far", LENGTH-2.2, True), ("far", None, False),
            ("near", -2.21, False), ("near", 2.21, False), ("near", -2.2, True),
        ]:
            with self.subTest(side=side, x=x):
                pose.return_value = dict(x_m=x, overhead=True)
                self.assertEqual(confirmed(dict(event, pose_side=side), {}, {}, []), expected)

    def test_preserve_detector_and_trim_when_replacing_a_toss(self):
        from snufspin.rally_pipeline import assemble, resolve
        track = dict(id="clip", video_sha256="hash", camera=dict(image_size_px=[1920, 1088]), samples=[],
                     frame_times_s=[i*.1 for i in range(100)])
        scores = dict(video_sha256="hash", hits_s=[2, 4], hit_peaks=[(2, .92), (3, .33), (4, .99)])
        pose = dict(id="clip", video_sha256="hash", timestamps_s=[], frames=[])
        with patch("snufspin.rally_pipeline.toss", return_value=True):
            events, options, poses = assemble("clip", track, scores, pose, [])
        raw = list(events["hits"])
        with patch("snufspin.rally_pipeline.confirmed", return_value=True):
            shown, shots, fits = resolve(events, options, poses, {})
        self.assertEqual([e["time_s"] for e in raw], [2, 4])
        self.assertEqual([e["time_s"] for e in shown], [3, 4])
        self.assertEqual([e["id"] for e in raw], [e["id"] for e in shown])
        self.assertEqual(shots["clip-0001"]["input"]["duration_s"], 1.)
        self.assertEqual(events["keep_s"], [[0., 6.2]])
        self.assertEqual(set(shots), set(fits))

    def test_weak_peak_without_posture_stays_trim_only(self):
        from snufspin.rally_pipeline import assemble, resolve
        track = dict(id="clip", video_sha256="hash", camera=dict(image_size_px=[1920, 1088]), samples=[],
                     frame_times_s=[i*.1 for i in range(100)])
        scores = dict(video_sha256="hash", hits_s=[], hit_peaks=[(.85, .79)],
                      net=[(1.21, .9)], hit_live=[(.85, .97)])
        pose = dict(id="clip", video_sha256="hash", timestamps_s=[], frames=[])
        events, options, poses = assemble("clip", track, scores, pose, [])
        self.assertEqual(len(events["opening_trials"]), 1)
        shown, shots, fits = resolve(events, options, poses, {})
        self.assertFalse(shown or shots or fits)
        self.assertAlmostEqual(events["keep_s"][0][1], 3.05)
