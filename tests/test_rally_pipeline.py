import unittest
from unittest.mock import patch

from snufspin.rally_pipeline import assemble, display_fit, recover_boundaries, resolve
from snufspin.rally_render import schedule


class RallyPipelineTest(unittest.TestCase):
    def setUp(self):
        self.track = dict(id="demo", video_sha256="test", frame_times_s=[i/10 for i in range(201)],
                          camera=dict(image_size_px=[1920, 1088]), samples=[])
        self.pose = dict(id="demo", video_sha256="test", timestamps_s=[], frames=[])
        self.scores = dict(video_sha256="test", hits_s=[2, 3],
                           hit_peaks=[(2, .86), (3, .9), (14, .40), (19, .399)])

    def test_windows_are_relative_but_edits_stay_on_source_clock(self):
        self.track["samples"] = [dict(time_s=i/10, pixel=[i, i]) for i in range(18, 76)]
        events, rows, poses = assemble("demo", self.track, self.scores, self.pose, [])
        self.assertEqual(events["keep_s"], [[0, 5.2], [12, 16.2]])
        self.assertEqual(len(events["hits"]), 2)
        first, second = (group[0]["input"] for group in rows.values())
        self.assertEqual([first["duration_s"], second["duration_s"]], [1, 3.5])
        self.assertEqual(first["detections"][-1]["pixel"], [29, 29])
        self.assertEqual(second["detections"][0]["time_s"], 0)
        self.assertEqual(second["detections"][-1]["pixel"], [64, 64])

    def test_empty_footage_and_unresolved_events(self):
        events, options, poses = assemble("demo", self.track, self.scores, self.pose, [])
        shown, shots, physics = resolve(events, options, poses, {})
        self.assertEqual(len(shown), 2)
        self.assertEqual(set(shots), set(physics))
        self.assertEqual(shown[0]["direction"], "unknown")
        self.assertIsNone(physics[shown[0]["id"]]["speed_kmh"])
        self.assertEqual(events["hits"][0]["reason"], "insufficient_observations")
        self.scores.update(hits_s=[], hit_peaks=[])
        events, _, _ = assemble("demo", self.track, self.scores, self.pose, [])
        self.assertEqual(events["keep_s"], [[0, 20.1]])

    def test_wrong_source_and_threshold(self):
        with self.assertRaises(ValueError):
            assemble("demo", self.track, self.scores, self.pose, [dict(video_sha256="other")])
        self.scores["hits_s"].append(14)
        with self.assertRaises(ValueError):
            assemble("demo", self.track, self.scores, self.pose, [])

    def test_incoming_direction_and_spin_guard(self):
        uid = "demo-0001"
        event = dict(id=uid, time_s=1)
        row = dict(id="a", input=dict(duration_s=1, camera={}, detections=[]))
        fit = dict(id="a", samples=[dict(time_s=t, position_m=[x, 5, 1])
                                   for t, x in [(0, 21), (.6, 5), (1, 2)]],
                   incoming_span_s=[0, .6], spin={"rpm": -2000, "class": "slice"})
        with patch("snufspin.rally_pipeline.quality", return_value=(10, 0)):
            shown, _, physics = resolve(dict(hits=[event]), {uid: [row]}, {uid: []}, {"a": fit})
        self.assertEqual(shown[0]["direction"], "incoming_to_near")
        self.assertIsNone(physics[uid]["spin"]["rpm"])
        self.assertEqual(fit["spin"]["rpm"], -2000)
        self.assertIsNone(display_fit({"spin": {"rpm": 3000}})["spin"]["class"])

    def test_bridge_only_inside_live_exchange(self):
        hits = [68.62, 70.17, 73.30, 74.78]
        peaks = [(71.85, .835), (71., .65)]
        self.assertEqual(recover_boundaries(hits, peaks, []), {71.85: .835})
        self.assertFalse(recover_boundaries(hits, peaks, [71.]))
        self.assertFalse(recover_boundaries(hits[1:3], peaks, []))
        self.assertFalse(recover_boundaries([1, 2, 27, 28], [(14, .85)], []))

    def test_net_ends_window_without_changing_edit(self):
        self.scores["net"] = [(2.01, .9), (2.2, .49), (2.6, .75)]
        self.track["samples"] = [dict(time_s=i/10, pixel=[i, i]) for i in range(18, 33)]
        events, rows, _ = assemble("demo", self.track, self.scores, self.pose, [])
        a, b = events["hits"]
        self.assertAlmostEqual(a["duration_s"], .6)
        self.assertTrue(a["net_terminated"])
        self.assertNotIn("net_terminated", b)
        self.assertEqual(rows[a["id"]][0]["input"]["detections"][-1]["pixel"], [25, 25])
        self.assertEqual(events["keep_s"], [[0, 5.2], [12, 16.2]])

    def test_failed_spline_never_supplies_side_or_metrics(self):
        for reason, height in [("no_finite_fit", 1), ("reprojection_support", 1),
                               ("no_bounce_detected", -2.71), ("no_bounce_detected", 5)]:
            event = dict(id="s", time_s=1., persistent=True, pose_side="near", contact_track_id="p")
            row = dict(id="a", input=dict(duration_s=1, camera=dict(world_to_camera=[[0,-1,0]]),
                                          detections=[]))
            fit = dict(method="one_arc_spline", samples=[dict(time_s=0, position_m=[20,5,height])],
                       reason=reason, speed_kmh=23, spin={"rpm": 900}, stroke="groundstroke")
            with patch("snufspin.rally_pipeline.quality", return_value=(10, 0)):
                shown, _, physics = resolve(dict(hits=[event]), {"s": [row]}, {"s": []}, {"a": fit})
            self.assertEqual(shown[0]["direction"], "incoming_to_far")
            self.assertFalse(physics["s"]["samples"])
            self.assertIsNone(physics["s"]["speed_kmh"])
            self.assertIsNone(physics["s"]["spin"]["rpm"])

    def test_join_uses_source_clock(self):
        cuts, indices = schedule([i/60 for i in range(241)], [[0, 1], [3, 4]])
        self.assertEqual(cuts, [(0, 30), (90, 120)])
        self.assertEqual(len(indices), 60)
        self.assertEqual(list(indices[29:31]), [58, 180])
