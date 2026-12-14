import unittest

from retention import plan
from tripod_audit import contact_gaps


class GuardAblation(unittest.TestCase):
    def test_independent_guards_and_outages(self):
        row = dict(frame_times_s=list(range(20)), id='a', camera={'image_size_px':[1920,1080]},
                   samples=[dict(time_s=5+i/60,pixel=[10*i,40]) for i in range(8)])
        weak = [dict(time_s=15,score=.5,observation_s=None)]
        self.assertEqual(plan(row,[],weak,weak=False,motion=False),plan(row,[],weak,False))
        self.assertEqual(plan(row,[],weak,motion=False)['keep_s'],[[13.5,16.5]])
        self.assertEqual(len(plan(row,[],weak,weak=False)['keep_s']),1)
        self.assertEqual(len(plan(row,[],weak)['keep_s']),2)
        self.assertEqual(plan(row,[],[],weak=False)['remove_s'],[])

    def test_only_between_contacts_and_preserve_stalls(self):
        base = dict(duration_s=60,remove_s=[],keep_s=[[0,60]])
        self.assertEqual(contact_gaps(base,[10,30],[],[])['remove_s'],[[15,25]])
        self.assertEqual(contact_gaps(base,[10,30],[20],[]),base)
        self.assertEqual(contact_gaps(base,[10,30],[],[[21,22]]),base)
        self.assertEqual(contact_gaps(base,[10],[],[]),base)
        self.assertEqual(contact_gaps(base,[10,22],[],[]),base)
