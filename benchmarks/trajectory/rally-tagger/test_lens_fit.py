import unittest

import cv2
import numpy as np

from lens_fit import fit, grid


class FitLens(unittest.TestCase):
    def test_both_projections(self):
        rng = np.random.default_rng(483)
        for model,project,d in [
            ('fisheye',cv2.fisheye.projectPoints,[-.08,.02,0,0]),
            ('pinhole',cv2.projectPoints,[-.12,.03,.001,.001,0])]:
            board = grid((9,6))
            images = []
            k = np.array([[700.,0,638],[0,704,362],[0,0,1]])
            while len(images)<16:
                r = rng.uniform(-.5,.5,3)
                t = rng.uniform([-9,-5,9],[1,0,15])
                pixels = project(board[:,None],r,t,k,np.array(d))[0]
                if (pixels>0).all() and (pixels<[1280,720]).all():
                    images.append(pixels)
            report = fit(model,(1280,720),(9,6),images[:12],images[12:])
            self.assertLess(report['check_p95_px'],.02)
            np.testing.assert_allclose(report['K'],k,atol=.02)
