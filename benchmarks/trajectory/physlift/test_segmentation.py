"""Integration checks against the release ODE process."""
from subprocess import Popen, PIPE
import unittest

import numpy as np

from .benchmark import simulation
from .segmentation import compare, edits, tracks, bounce_candidates


class SegmentationTests(unittest.TestCase):
    def setUp(self):
        self.proc = Popen(["rust/shot-model/target/release/snufspin-shot", "rally"],
                          stdin=PIPE, stdout=PIPE, text=True)
        self.camera = dict(position_m=[-6., 5., 2.], principal_px=[960., 544.],
                           image_size_px=[1920, 1088], focal_px=[1200., 1200.],
                           world_to_camera=[[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])
        _, _, self.hit, self.data = next(simulation(self.proc, self.camera, 1,
                                                    np.random.default_rng(731)))

    def tearDown(self):
        self.proc.stdin.close()
        self.proc.stdout.close()
        self.assertEqual(self.proc.wait(), 0)

    def test_common_holdout_and_assignment(self):
        measurements = self.data[0][0]+self.data[1][0]
        t, xy, held = next(tracks(measurements, 1))
        cuts = [np.searchsorted(t, d[1]) for d in self.data]
        i = np.searchsorted(t, self.hit)
        player = self.data[0][3][-1, :2].tolist()
        def run(holdout):
            return compare(self.proc, self.camera, t, xy, holdout, cuts, [(i, player)])

        r = run(held)
        self.assertEqual(r["reason"], "split", r)
        self.assertLess(abs(r["hit_s"]-self.hit), .02)
        self.assertEqual(len(r["single"]["errors_px"]), len(held))
        self.assertEqual(len(r["split"]["errors_px"]), len(held))
        self.assertTrue(set(t).isdisjoint(r["held_s"]))
        self.assertAlmostEqual(r["single"]["loss"]-r["split"]["loss"]-r["penalty"], r["gain"])
        # Replacing validation pixels must affect scores only.
        changed = run([dict(obs, pixel=[1., 1.]) for obs in held])
        for name in ("single_params", "split_params", "hit_s"):
            self.assertEqual(r[name], changed[name])
        self.assertNotEqual(changed["reason"], "split")
        self.assertEqual(run(held[:3])["reason"], "few_held")
        self.assertEqual(edits([r], [(-1., 2.)]), ([r["hit_s"]], []))
        self.assertEqual(edits([r], [(-1., self.hit), (self.hit, 2.)]), ([], []))

    def test_no_hit_in_one_shot(self):
        t, xy, held = next(tracks(self.data[0][0], 1))
        a = np.searchsorted(t, 0.)
        # Challenge a real bounce with a fictitious second bounce and hit.
        result = compare(self.proc, self.camera, t, xy, held, (a, a+11),
                         [(a+4, self.data[0][3][-1, :2].tolist())])
        self.assertNotEqual(result["reason"], "split")
        self.assertIn(a, bounce_candidates(t, xy))

    def test_merge_protects_unrelated_calls(self):
        row = dict(reason="merge", gain=-50, hit_s=1.03, start_s=.5, end_s=1.8)
        self.assertEqual(edits([row], [(0., .9), (1., 2.)]), ([], [1.]))
        self.assertEqual(edits([row], [(0., .9), (1., 1.3), (1.4, 2.)]), ([], []))
