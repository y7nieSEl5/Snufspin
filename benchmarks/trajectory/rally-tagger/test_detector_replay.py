import unittest

import numpy as np

from detector_score import score
from racketvision import candidates


class DetectorTest(unittest.TestCase):
    def test_component_order_mass_and_peak_threshold(self):
        hm = np.zeros((16, 24), dtype=np.float32)
        hm[1, 1] = 0.99
        hm[4:6, 6:10] = 0.75
        hm[12, 15] = 0.5
        hm[12, 16] = 0.3
        hm[1, 20] = 0.09
        strong, weak = candidates(hm, 2, 3)
        self.assertEqual(len(strong), 2)
        self.assertEqual(strong[0], [16, 15, 6])
        self.assertEqual(weak, [[30, 36, 0.5]])

    def test_mask_and_duplicate(self):
        stats = score(dict(hits_s=[1.0, 2.0], approx_s=[3.0]), [1.02, 1.08, 1.92, 2.98])
        self.assertEqual(stats["matches"], 2)
        self.assertEqual(stats["tight"], 1)
        self.assertEqual(stats["unmatched"], [1.08])
