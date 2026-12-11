import unittest

from audit_errors import audit_clip, diagnostics, launch, neighborhood


class AuditTests(unittest.TestCase):
    def test_event_neighborhoods_preserve_overlap_and_missing_marks(self):
        row = dict(hit_delta_ms=-300, bounce_delta_ms=105, net_delta_ms=None)
        self.assertEqual(neighborhood(row, 100), "hit")
        self.assertEqual(neighborhood(row, 300), "hit+bounce")

    def test_early_tangent_ignores_rebound_and_abstains_on_long_gaps(self):
        samples = [dict(time_s=t, position_m=[1 + 10 * t, 2, 3]) for t in (.03, .05, .07)]
        samples.append(dict(time_s=.09, position_m=[9, 9, 9]))
        estimate = launch(samples, .08)
        self.assertAlmostEqual(estimate["x0_m"], 1.)
        self.assertAlmostEqual(estimate["early_kmh"], 36.)
        self.assertEqual(launch(samples, .06), {})
        self.assertEqual(launch([dict(s, time_s=s["time_s"] + .2) for s in samples], .4), {})

    def test_reprojection_joins_by_time_and_uses_calibrated_horizon(self):
        cam = dict(focal_px=[100, 100], principal_px=[50, 40], position_m=[0, -1, 1],
                   world_to_camera=[[1, 0, 0], [0, 0, -1], [0, 1, 0]], image_size_px=[100, 80])
        ds = [dict(time_s=0, pixel=[5, 40]), dict(time_s=.10000000149, pixel=[50, 40]),
              dict(time_s=.2, pixel=[60, 40])]
        samples = [dict(time_s=t, position_m=[0, 1, 1]) for t in (.1, .2)]
        fit = dict(method="one_arc_spline", reason=None, speed_kmh=30, samples=samples,
                   confidence=[1, 1, .1], incoming_span_s=[.1, .2])
        row = diagnostics(dict(camera=cam, detections=ds), fit)
        self.assertEqual(row["median_error_px"], 5)
        self.assertEqual(row["support_8px"], 1.)
        self.assertEqual(row["horizon_px"], 0.)

    def test_missed_mark_cannot_reuse_a_matched_call(self):
        track = dict(video_sha256="a", timestamps_s=[0, .2, .4, .6], ball_track=[])
        marks = dict(frames=[0, 3], video_sha256="a", hit_frames=[1, 2], downtime_frames=[],
                     events=[dict(kind="hit", frame=i) for i in (1, 2)])
        calls = [dict(id="a", time_s=.21, direction="incoming_to_far")]
        cam = dict(focal_px=[100, 100], principal_px=[50, 40], image_size_px=[100, 80],
                   world_to_camera=[[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        ds = [dict(time_s=t, pixel=[50, 40]) for t in (.1, .2)]
        shots = {"a": dict(input=dict(camera=cam, detections=ds, duration_s=.2))}
        fits = {"a": dict(method="unresolved", reason="gap", speed_kmh=None, samples=[])}
        rows, misses, _ = audit_clip("clip", marks, track, calls, shots, fits)
        self.assertEqual(rows[0]["group"], "matched")
        self.assertEqual(len(misses), 1)
        self.assertIsNone(misses[0]["paired_300ms"])
        self.assertTrue(misses[0]["inside_window"])
