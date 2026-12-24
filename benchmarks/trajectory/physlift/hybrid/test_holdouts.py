import unittest
from collections import Counter

from holdout_score import calibration_groups, candidates, metrics
from holdouts import GROUPS, split


class TestHoldouts(unittest.TestCase):
    def test_disjoint_rotation(self):
        keys = "p2 p3 t1 t2 t3 v5 b1 b2 b3 b4 b5 b6 b8 c1 c2 c3 c4 u1 u2 u3 u4 u5 u6 u7 d1 d2 d4 e1 e2".split()
        counts = [Counter() for _ in range(3)]
        for group in GROUPS:
            subsets = split(group, keys)
            previous, first, second = calibration_groups(group, keys)
            self.assertEqual(first, subsets[1])
            self.assertEqual(split(previous, keys)[2], second)
            self.assertTrue(set(first).isdisjoint(second + subsets[2]))
            self.assertTrue(set(second).isdisjoint(subsets[2]))
            self.assertTrue(set(split(previous, keys)[0]).isdisjoint(subsets[2]))
            for c, s in zip(counts, subsets):
                c.update(s)
            self.assertEqual(Counter(sum(subsets, [])), Counter(keys))
        for c, n in zip(counts, (4, 1, 1)):
            self.assertEqual(c, Counter({k: n for k in keys}))
        _, dev, test = split("p", keys)
        self.assertEqual(dev, ["t1", "t2", "t3"])
        self.assertEqual(test, ["p2", "p3"])

    def test_masks(self):
        class Scorer:
            @staticmethod
            def peaks(frame, k, threshold):
                return [(t, 0.8) for t in frame]

        labels = {"p2": dict(unknown_s=[[0, 1]], approx_s=[2.0], hits_s=[0.5, 1.0, 2.0, 3.0])}
        points = candidates(Scorer, labels, {"p2": [0.0, 1.0, 1.92, 2.07, 3.0]})
        self.assertEqual(points["p2"], ([1.0, 3.0], [(1.0, 0.8), (3.0, 0.8)]))

    def test_pooled_score(self):
        row = metrics(5, 8, 12)
        self.assertEqual(row["extra"], 3)
        self.assertEqual(row["missed"], 7)
        self.assertEqual(row["f1"], 0.5)
        self.assertEqual(metrics(0, 0, 2)["precision"], 0)


if __name__ == "__main__":
    unittest.main()
