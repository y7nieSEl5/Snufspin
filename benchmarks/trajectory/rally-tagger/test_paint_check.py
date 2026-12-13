import unittest

import numpy as np

from paint_check import paint, paired


class PaintChecks(unittest.TestCase):
    def test_recenter_paint_and_ignore_occlusion(self):
        image = np.zeros((100,160),np.uint8)
        image[53:56, :80] = 200
        points = paint(image,(5,50,150,50))
        self.assertGreater(len(points),40)
        self.assertLess(len(points),60)
        np.testing.assert_allclose(points[:,1],54,atol=.1)

    def test_compare_only_common_shots(self):
        self.assertEqual(paired({3:10,8:1},{2:11,3:4}),
                         dict(n=1,median=[10,4],improved=1))
        self.assertEqual(paired({3:2},{1:2}),dict(n=0))
