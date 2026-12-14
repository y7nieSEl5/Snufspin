import unittest

import cv2
import numpy as np

from lens import Lens


def profile(model='pinhole', d=None):
    return dict(camera_model=model, dist_coeffs=d, image_shape=dict(width=1280,height=720),
                K=[[800,0,639.5],[0,800,359.5],[0,0,1]])


class LensTest(unittest.TestCase):
    def test_clean_profile_passes_through(self):
        lens = Lens.from_calibration(profile(), (640,360))
        self.assertEqual(lens.intrinsics()['principal_px'], [319.5,179.5])
        frames = [[],[[17,20,4]]]
        self.assertIs(lens.candidates(frames,{})[0],frames)
        with self.assertRaises(ValueError):
            lens.image(np.zeros((720,1280)))

    def test_rays_scores_and_priors(self):
        xyz = np.array([[.24,-.15,1.],[-.3,.06,1.]]).reshape(-1,1,3)
        for model,d in [('fisheye',[-.12,.02,0,0]), ('pinhole',[-.08,.01,0,0,0])]:
            lens = Lens.from_calibration(profile(model,d),(640,360))
            forward = cv2.fisheye.projectPoints if lens.fisheye else cv2.projectPoints
            raw = forward(xyz,np.zeros(3),np.zeros(3),lens.k,lens.d)[0][:,0]
            frames = [[],[[*raw[0],5],[*raw[1],3]],[[9999,0,2]]]
            mapped, prior = lens.candidates(frames,{1:raw[1],2:[9999,0]})
            self.assertEqual(len(mapped),3)
            self.assertEqual(mapped[0]+mapped[2],[])
            self.assertEqual(list(prior),[1])
            self.assertEqual(mapped[1][1][:2],prior[1])
            self.assertEqual([b[2] for b in mapped[1]],[5,3])
            np.testing.assert_allclose(np.array(mapped[1])[:,:2],xyz[:,0,:2]*400+[319.5,179.5],atol=1e-5)

    def test_invalid_profiles(self):
        for cal in [profile('unknown'),profile('fisheye'),profile('pinhole',[float('nan')]*4)]:
            with self.assertRaises(ValueError):
                Lens.from_calibration(cal,(1280,720))
