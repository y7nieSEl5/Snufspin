import unittest
from subprocess import Popen, PIPE

import numpy as np

from .benchmark import simulation, prepare, request
from .challenge import decide, matched, compare


class PairTests(unittest.TestCase):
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

    def solve(self, arm="A", offset=0, radius=0, rescue=False):
        return request(self.proc, shots=prepare(self.camera, self.data, arm),
                       hit_s=self.hit+offset, radius_s=radius, rescue=rescue,
                       times=[d[2] for d in self.data])

    def test_fixed_and_bounded(self):
        result = self.solve()["joint"]
        self.assertEqual(result["hit_s"], self.hit)
        self.assertLess(result["gap_m"], .06)
        adjusted = self.solve(offset=.04, radius=.08)["joint"]["hit_s"]
        self.assertLess(abs(adjusted-self.hit), .04)
        self.assertLessEqual(abs(adjusted-self.hit-.04), .08)
        self.assertEqual(self.solve(offset=.2)["joint"]["error"], "invalid_hit_window")

    def test_rescue_is_explicit(self):
        self.assertIn("error", self.solve("B2")["joint"])
        fit = self.solve("B2", rescue=True)
        self.assertIn("error", fit["independent"][0])
        self.assertTrue(fit["joint"]["rescued"])

    def test_full_window_competitors(self):
        shots = prepare(self.camera, self.data, "A")
        times = [self.hit-.02, self.hit+.02]
        player = self.data[0][3][-1, :2].tolist()
        split = request(self.proc, shots=shots, hit_s=self.hit, radius_s=.08,
                        rescue=False, times=[times, times], player=player)
        self.assertLess(split["gap_m"], .06)
        self.assertEqual(len(split["shots"][1]["path"]), len(times))
        single = request(self.proc, single=shots[0], times=times)
        self.assertTrue(single["supported"])
        self.assertEqual(len(single["shot"]["path"]), len(times))
        # A late outlier beyond the usual 600 ms cutoff still contributes.
        shots[0]["views"][0]["outgoing"].append(
            dict(time_s=.65, pixel=[100., 300.], confidence=1.))
        late = request(self.proc, single=shots[0], times=times)
        self.assertGreater(late["cost"], single["cost"])

    def test_continuation(self):
        t = np.arange(-8, 9)/60
        xyz = np.array([12, 5, 1.2])+np.outer(t, [16, 2, 1])+np.outer(t*t, [0, 0, -4.903325])
        from benchmarks.trajectory.two_arc.ode_benchmark import project
        pixels = np.array([project(self.camera, x) for x in xyz])
        result = compare(t, pixels, self.camera, [[12, 5]], np.arange(len(t))%3!=0)
        self.assertEqual(result["alternative"], "flight")
        self.assertLess(result["gain"], 0)


class DecoderTests(unittest.TestCase):
    def test_split_merge_and_abstention(self):
        rows = [dict(t=t, alternative="flight", flight=2, gain=-6, hit=8)
                for t in (.98, 1., 1.02)]
        self.assertEqual(decide([1.], rows), ([], [1.]))
        self.assertEqual(decide([1.], rows[:1]), ([], []))
        peaks = [dict(t=t, gain=9, hit=12) for t in (1.4, 1.43)]
        self.assertEqual(decide([1.], peaks, [(1., 1.3)]), ([], []))
        self.assertEqual(decide([1.], peaks, [(1., 2.)]), ([1.4], []))
        self.assertEqual(len(matched([1.], [.95, 1.05])), 1)
