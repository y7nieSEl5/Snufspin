import unittest
from pathlib import Path

import numpy as np

from reacquire import paths, views
from reacquire_net import additions, predict
from reacquire_select import departure, merge, recover, select


class ReacquisitionTests(unittest.TestCase):
    def setUp(self):
        self.ts = np.arange(60) / 60
        self.track = dict(
            id="trial", video_sha256="a", frame_times_s=self.ts.tolist(),
            camera=dict(position_m=[-6, 5, 2], focal_px=[1200, 1200],
                        principal_px=[960, 540], image_size_px=[1920, 1080],
                        world_to_camera=[[0, -1, 0], [0, 0, -1], [1, 0, 0]]),
            samples=[],
        )
        self.pool = [[[950 + 4 * i, 575 - i, 0.8]] if i >= 39 else [] for i in range(60)]
        self.raw = dict(video_sha256="a", blobs=self.pool)
        self.weak = dict(video_sha256="a", weak=[[] for _ in self.ts], different=0)

    def test_reverse_on_irregular_clock(self):
        ts = self.ts.copy()
        ts[1::2] += 0.001
        (path,) = paths(ts, self.pool, True)
        self.assertEqual([p[0] for p in path], list(range(39, 60)))

    def test_fresh_run_without_anchor_or_pose(self):
        result = views(self.track, self.raw, self.weak)
        self.assertEqual(result["both"], result["motion"])
        for row in result.values():
            self.assertGreater(len(row["samples"]), 10)
            for s in row["samples"]:
                i = self.ts.searchsorted(s["time_s"])
                self.assertEqual(s["pixel"], self.pool[i][0][:2])
        self.assertEqual(self.track["samples"], [])

    def test_reject_wrong_source_and_clock(self):
        with self.assertRaises(ValueError):
            views(self.track, dict(self.raw, video_sha256="b"), self.weak)
        with self.assertRaises(ValueError):
            views(self.track, self.raw, dict(self.weak, weak=[]))
        with self.assertRaises(ValueError):
            views(self.track, self.raw, self.weak, pose=dict(id="another"))
        with self.assertRaises(ValueError):
            recover(self.track, {}, dict(self.track, id="another"), {}, [])

    def test_trajectory_and_toss(self):
        u = self.ts - 0.4
        flight = np.c_[self.ts, 5*u, 2-3*u]
        flight[32, 1] += 7
        self.assertTrue(departure(flight, 0.4))
        self.assertFalse(departure(np.c_[self.ts, u, 2+5*u], 0.4))
        self.assertFalse(departure(flight + [0, 20, 0], 0.4))
        self.assertFalse(departure(flight[:30], 0.4))

    def test_base_priority(self):
        prob = np.zeros(30)
        prob[[2, 24]] = 0.95
        self.assertEqual(additions(self.ts, [0.1], prob), [0.1, 0.8])
        self.assertEqual(merge([0.1], [0.08, 0.9]), [0.1, 0.9])
        self.assertEqual(select(self.track, [0.1], [], prob, prob), [0.1])
        with self.assertRaises(ValueError):
            select(self.track, [], [], prob, prob[:-1])

    def test_both_checkpoints(self):
        for mode, width in [("motion", 48), ("ball", 32)]:
            model = Path(__file__).with_name("reacquire-" + mode + ".npz")
            pred = predict(np.zeros((80, width), np.float32), model)
            self.assertEqual(pred.shape, (80,))
            self.assertTrue(np.all((pred >= 0) & (pred <= 1)))
