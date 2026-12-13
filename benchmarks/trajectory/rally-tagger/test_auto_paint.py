import unittest
import numpy as np
from auto_paint import refine


class AutoPaint(unittest.TestCase):
    def test_missing_paint_preserves_input(self):
        camera = dict(position_m=[-6,-3,1.6],focal_px=[1690,1690],principal_px=[960,540],
                      world_to_camera=[[.707,-.707,0],[0,0,-1],[.707,.707,0]])
        got, report = refine(np.zeros((1080,1920),dtype=np.uint8),camera)
        self.assertIs(got,camera)
        self.assertEqual(report['status'],'weak')
