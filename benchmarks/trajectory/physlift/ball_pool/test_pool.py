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


if __name__ == "__main__":
    unittest.main()
