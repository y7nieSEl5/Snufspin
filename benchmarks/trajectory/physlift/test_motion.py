import unittest

import numpy as np

from .depth_trial import anchors
from .motion_events import auc, contrast, match_pairs, motion_features, pair, peaks, valid
from .motion_replay import rerank
from .motion_stereo import nearest


class MotionTests(unittest.TestCase):
    def test_trace_pairs(self):
        self.assertEqual(match_pairs([1, 1.14], [1.06, .91]), ((1, .91), (1.14, 1.06)))
        self.assertEqual(match_pairs([1], [.93, 1.02]), ((1, 1.02),))
        self.assertEqual(match_pairs([56.039], [55.839]), ())

    def setUp(self):
        self.t=np.arange(61)/60
        self.row=dict(frame_times_s=self.t.tolist(),
                      states=[[0,0,1,20 if t<.5 else -20,0,0] for t in self.t],
                      probabilities=[[.9 if i==30 else 0.,0.,0.] for i in range(61)])

    def test_speed_preserving_turn(self):
        x=motion_features(self.row,np.array([.5]))[0]
        self.assertEqual(x[3],40)
        self.assertEqual(x[5],400)
        self.assertEqual(x[8],0)
        self.assertEqual(x[12],40)

    def test_budget(self):
        track=dict(samples=[dict(time_s=t,pixel=[t,0]) for t in self.t],
                   camera=dict(focal_px=[1200,1200]))
        model=dict(columns=[1],center=[0],scale=[1],weights=[0,1])
        self.assertEqual(rerank(model,self.row,track,[.1]),[.5])
        self.assertEqual(rerank(model,self.row,track,[]),[])

    def test_masks(self):
        ref=dict(unknown_s=[[.45,.55]],approx_s=[.8])
        self.assertFalse(valid(.85,ref))
        self.assertEqual(len(peaks(self.row,ref)),0)

    def test_matching(self):
        self.assertEqual(pair([.1,.19],[.17]),{.19})
        self.assertEqual(pair([.1,.19],[.17,.2]),{.1,.19})
        self.assertEqual(auc([True,False],[1,1]),.5)
        self.assertEqual(contrast({"a":[.2]},{"a":[]},{"a":[.2]})["delta"],1)

    def test_nearest(self):
        np.testing.assert_array_equal(nearest(np.array([1.,2.,3.]),np.array([0.,1.9,4.])),[0,1,2])

    def test_prior_budget_and_clock(self):
        obs=[dict(time_s=2+i/60) for i in range(10)]
        case=dict(views=[dict(incoming=obs[:6],outgoing=obs[6:])],seed={})
        state=[(dict(time_s=i/60),10+i,.1 if i==0 else .5+i*.04,i+1) for i in range(10)]
        sets=anchors(case,state,2)
        for i in (1,2,5):
            self.assertAlmostEqual(sum(a["sigma_m"]**-2 for a in sets[i]),1/16)
            self.assertTrue(all(2<a["time_s"]<=2.15 for a in sets[i]))
        self.assertAlmostEqual(sum(a["sigma_m"]**-2 for a in sets[3]),6/16)
