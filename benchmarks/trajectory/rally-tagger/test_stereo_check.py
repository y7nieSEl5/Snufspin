import unittest

import numpy as np

from stereo_check import flight, intersect


class StereoCheck(unittest.TestCase):
    def test_geometry_and_crossing(self):
        t = np.arange(0, 1, 1/60)
        dt = t[:,None]-1
        p = [19,6,.033]+dt*[14,1,-6]+dt**2*[-2,0,-6]
        def camera(c,lag):
            u = p-c
            return t+lag, u/np.linalg.norm(u,axis=1)[:,None], np.array(c)
        a,b = camera([-5,-3,2],0),camera([27,-3,2],.33)
        times,xyz,error = intersect(a,b,.33)
        self.assertGreater(len(times),50)
        np.testing.assert_allclose(xyz,p[np.rint(times*60).astype(int)],atol=1e-8)
        xyz[10]+=1
        fit = flight((times,xyz,error),0,1)
        np.testing.assert_allclose(fit['landing'],[19,6],atol=.02)
        self.assertAlmostEqual(fit['crossing'],1,places=2)
        self.assertEqual(fit['spin'],'topspin')
        self.assertIsNone(flight((times[:20],xyz[:20],error[:20]),0,1))
        self.assertIsNone(flight((times,xyz,error+1),0,1))
