"""Stereo audit invariants and detector interventions."""

import unittest

import numpy as np

from lens import Lens
from motion_support import apply, recover
from stereo_audit import (
    checked_external,
    consensus,
    correction,
    counts,
    distances,
    positions,
    replace,
    sync,
)
from stereo_score import summarize


class StereoAuditTest(unittest.TestCase):
    def test_holdout(self):
        t = np.arange(-9, 10) / 60
        p = np.column_stack([10 + 20 * t, 5 + t, 1 - 5 * t * t])
        p[8:11] = 900
        points = (t, p, np.zeros(len(t)))
        query = np.array([0.0, 0.14])
        estimated = positions(points, query, True)
        np.testing.assert_allclose(estimated[0], [10.0, 5.0, 1.0])
        self.assertNotIn(1, estimated)
        self.assertNotIn(0, positions(points, query, False))

    def test_sync_rejects_no_support(self):
        ts = np.arange(0.0, 1.0, 0.1)
        a = (ts, np.tile([1.0, 0.0, 0.0], (len(ts), 1)), np.array([-5.0, 4.0, 1.0]))
        b = (ts, np.tile([0.0, 1.0, 0.0], (len(ts), 1)), np.array([4.0, -1.0, 50.0]))
        self.assertFalse(sync(a, b)["accepted"])

    def test_external_disagreement_and_timing(self):
        a = {i: [float(i), 0.0] for i in range(21)}
        b = {i: [float(i), 2.0] for i in range(21)}
        b[0] = [500.0, 0.0]
        self.assertNotIn(0, consensus([a, b]))
        # A close frame cannot certify its own projection.
        self.assertFalse(checked_external(a, b, np.arange(21) * 0.01))
        self.assertIn(0, checked_external(a, b, np.arange(21)))
        self.assertFalse(checked_external(a, {i: [i, 20.0] for i in b}, np.arange(21)))

    def test_funnel_and_counterfactual(self):
        row = replace({"frame_times_s": [0.0, 1.0, 2.0]}, {0: [5.0, 5.0], 1: [80.0, 80.0]})
        data = {
            "blobs": [[[5.0, 5.0, 1.0]], [[6.0, 6.0, 1.0]], []],
            "selected": {},
            "weak": [[], [], [[5.0, 5.0, 0.1]]],
        }
        proxy = {i: [5.0, 5.0] for i in range(3)}
        err = distances(row, data, proxy)
        result = counts(err, 12)
        self.assertEqual(
            [result[k] for k in ("tracked", "rejected", "no_candidate", "weak_only")], [1, 1, 1, 1]
        )
        fixed = correction(row, data, proxy, "candidate")
        self.assertEqual(len(fixed["samples"]), 2)
        self.assertEqual(fixed["samples"][1]["pixel"], [6.0, 6.0])
        self.assertEqual(len(correction(row, data, proxy, "projected")["samples"]), 3)
        self.assertEqual(row["samples"][1]["pixel"], [80.0, 80.0])

    def test_nonrecursive(self):
        t = np.arange(10) / 60
        track = {i: [10.0 * i, 30.0] for i in (0, 1, 2)}
        weak = [[[10.0 * i, 31.0, 0.3]] for i in range(10)]
        weak[3] = [[400.0, 1.0, 0.3]]
        self.assertEqual(recover(t, track, weak), track)
        recovered = recover(t, track, weak, True)
        self.assertEqual(set(recovered), {0, 1, 2, 4, 5})
        self.assertEqual(recovered[4], [40.0, 31.0])
        self.assertEqual(track[1], [10.0, 30.0])

    def test_single_camera_source_and_bridge(self):
        times = [i / 60 for i in range(7)]
        row = replace(
            {
                "frame_times_s": times,
                "video_sha256": "A",
                "camera": {"image_size_px": [1920, 1088]},
            },
            {i: [10.0 * i, 100.0] for i in range(7) if i != 3},
        )
        cache = {
            "video_sha256": "A",
            "blobs": [[[10.0 * i, 100.0, 8.0]] if i != 3 else [] for i in range(7)],
            "selected": {},
        }
        weak = {"video_sha256": "A", "weak": [[] for _ in times]}
        weak["weak"][3] = [[31.0, 101.0, 0.3]]
        lens = Lens((1920, 1088), np.eye(3), np.array([]), False)
        new = apply(row, cache, weak, lens)
        self.assertEqual(len(row["samples"]), 6)
        self.assertEqual(new["samples"][3]["pixel"], [31.0, 101.0])
        for invalid in (dict(weak, video_sha256="B"), dict(weak, different=1), dict(weak, weak=[])):
            with self.assertRaises(ValueError):
                apply(row, cache, invalid, lens)

    def test_net_gain_does_not_hide_regressions(self):
        truth = {"a": [1.0, 2.0, 3.0]}
        arms = {"old": {"a": [0.99, 1.03, 2.0]}, "new": {"a": [2.0, 3.0]}}
        result = summarize(truth, arms)
        self.assertEqual((result["new"]["gain"], result["new"]["loss"]), (1, 1))
        self.assertEqual(result["old"]["matched"], 2)
