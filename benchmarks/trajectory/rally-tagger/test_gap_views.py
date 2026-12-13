import unittest
import numpy as np

from gap_views import nearest, residual


class OtherCameraTest(unittest.TestCase):
    def test_nearest(self):
        values = np.array([0., .03, .05])
        self.assertEqual(nearest(values, np.array([-.1, .02, .049, .09])).tolist(), [0,1,2,2])

    def test_residual_ignores_calibration_half_and_long_gap(self):
        camera = dict(position_m=[0,0,0], world_to_camera=np.eye(3), image_size_px=[100,100],
                      focal_px=[10,10], principal_px=[50,50])
        other = dict(camera=camera, samples=[dict(time_s=t,pixel=[50,50])
                     for t in [10.,10.03,40.,40.03,40.15]])
        fit = dict(samples=[dict(time_s=t,position_m=[3,4,10]) for t in [10.01,40.01,40.09]])
        self.assertEqual(residual(fit,0.,other,0.), [5.])
