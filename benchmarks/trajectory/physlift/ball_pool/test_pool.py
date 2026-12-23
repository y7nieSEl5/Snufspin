import unittest
import numpy as np
from legs import propose, body_mask
from audit import summary


class PoolTest(unittest.TestCase):
    def test_crossing(self):
        t = np.arange(7) / 60
        clouds = [[[100 + 10 * i, 90, 1], [160 - 10 * i, 90, 0.8]] for i in range(7)]
        for clock in (t, -t):
            legs = propose(clock, clouds)
            for s in (-1, 1):
                self.assertTrue(
                    any(
                        len(leg) == 7 and (leg[6][0] - leg[0][0]) * s == 60
                        for leg in legs
                    )
                )
            self.assertLessEqual(len(legs), 8)

    def test_missing_pose_and_wrist(self):
        p = np.zeros((17, 3))
        p[[5, 6, 11, 12, 9]] = [
            [10, 10, 1],
            [40, 10, 1],
            [10, 60, 1],
            [40, 60, 1],
            [16, 15, 1],
        ]
        xy = np.array([[24, 45], [16, 15], [47, 38]], float)
        self.assertFalse(body_mask(xy, [dict(keypoints=None)], None).any())
        mask = body_mask(
            xy, [dict(keypoints=p.tolist(), box_xyxy_px=[0, 0, 60, 100])], None
        )
        self.assertEqual(mask.tolist(), [True, False, False])

    def test_no_pair_or_no_motion(self):
        self.assertFalse(propose([0, 0.02, 0.04], [[], [], []]))
        self.assertFalse(propose([0, 0.02, 0.04], [[[1, 1, 1]]] * 3))

    def test_per_leg_purity(self):
        leg = dict(available=5, support=[3, 2, 3], length=[10, 3, 5])
        d = summary(
            {
                "x": {
                    "src": dict(
                        frames=10, center=0, points=20, count=10, before=leg, after=leg
                    )
                }
            }
        )
        self.assertEqual(d["src"]["1"], [0, 0])
        self.assertEqual(d["src"]["4"], [2, 1])


class DetectorTest(unittest.TestCase):
    def test_transient(self):
        from transient import peaks

        background = np.full((90, 100, 3), 60, np.uint8)
        current = background.copy()
        current[40:43, 50:53] = [0, 220, 220]
        self.assertEqual(peaks([background] * 3), [])
        self.assertEqual(peaks([background, current, background])[0][:2], [51, 41])

    def test_cross_source(self):
        from audit import corroborated, budget

        a = {i: [10 * i, 0] for i in range(5)}
        b = {i: [10 * i, 40] for i in range(5)}
        c = {i: [10 * i + 1, 40] for i in range(5)}
        self.assertEqual(corroborated([[a, b], [c]]), [c, a])
        cloud = np.array([[20 * i, 100, i / 50] for i in range(50)])
        self.assertEqual(len(budget(cloud, cloud)), 32)

    def test_grids(self):
        from tiles import grid, merge

        cover = np.zeros((1088, 1920), int)
        for x, y, w, h in grid(1920, 1088):
            cover[y : y + h, x : x + w] += 1
        self.assertGreaterEqual(cover.min(), 2)
        self.assertEqual(merge([[0, 0, 0.2], [0, 1, 0.4]]), [[0, 1, 0.4]])


if __name__ == "__main__":
    unittest.main()
