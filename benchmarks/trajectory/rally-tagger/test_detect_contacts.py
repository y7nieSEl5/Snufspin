import unittest
from detect_contacts import select


class HitDetector(unittest.TestCase):
    def detect(self,old,score,evidence=None):
        frames = dict(frame_times_s=[0.,1.,2.],probabilities=[[0]*3,[score,0,0],[0]*3])
        return select('clip',old,frames,evidence)

    def test_midpoint_and_temporal_gate(self):
        hits,_ = self.detect([1.08],.46)
        self.assertAlmostEqual(hits[0]['time_s'],1.04)
        self.assertFalse(self.detect([1.3],.46)[0])
        self.assertTrue(self.detect([1.3],.56)[0])

    def test_insufficient_physics_preserves_candidate(self):
        self.assertTrue(self.detect([1.],.5,{})[0])
        ev = {('clip',1.):dict(continuous=2.,improvement=.1)}
        hits,log = self.detect([1.],.5,ev)
        self.assertFalse(hits)
        self.assertEqual(log[0]['reason'],'continuous')
        self.assertTrue(self.detect([1.],.75,ev)[0])

    def test_no_observations(self):
        self.assertFalse(self.detect([],.58)[0])
        self.assertTrue(self.detect([],.8)[0])
