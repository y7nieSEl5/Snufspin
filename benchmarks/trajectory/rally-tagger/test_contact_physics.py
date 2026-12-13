import unittest
import numpy as np
from contact_physics import compare, windows
from contact_features import trends


class ContactTest(unittest.TestCase):
    def test_turn(self):
        t = np.arange(-12,13)/60
        p = np.column_stack((t*400,abs(t)*300))
        self.assertLess(trends(t,p,.2)['horizontal'],0)
        p[:,0] = abs(p[:,0])
        p[3] += 500
        self.assertGreater(trends(t,p,.2)['horizontal'],.7)

    def test_common_support(self):
        cam = dict(position_m=[0,0,0],world_to_camera=np.eye(3).tolist(),
                   focal_px=[1,1],principal_px=[0,0])
        row = dict(camera=cam,samples=[dict(time_s=i/60,pixel=[0,0]) for i in range(60)])
        self.assertFalse(windows(row,.03))
        data = windows(row,.5)
        fits = [dict(samples=[dict(time_s=d['time_s'],position_m=[x,0,1])
                             for d in p['detections']]) for p,x in zip(data,[5,1,1])]
        self.assertEqual(compare(fits,data)['improvement'],4)
        fits[1]['samples'] = []
        self.assertEqual(compare(fits,data),{})
