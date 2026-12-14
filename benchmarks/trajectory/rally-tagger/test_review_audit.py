import unittest
from review_audit import labels_for
from retention import measure


class MaskedReview(unittest.TestCase):
    def setUp(self):
        self.clips = dict(x=dict(times=list(range(20)),independent=True,video_sha256='abc'))
        self.state = dict(revision=2,videos=dict(x='abc'),clips=dict(x=dict(done=False,marks=[
            dict(kind='live',frame=3),dict(kind='hit',frame=4),dict(kind='hit',frame=9),
            dict(kind='hit',frame=12),dict(kind='dead',frame=15)])))
        self.policy = dict(revision=2,initial=dict(x='unknown'),exclude_frames=dict(x=[[7,11]]))

    def test_masked_contact_and_grouping(self):
        row = labels_for(self.clips,self.state,self.policy)['x']
        self.assertEqual(row['unknown_s'],[[0,3],[7,11]])
        self.assertFalse(row['complete'])
        pred = dict(video_sha256='abc',duration_s=20,remove_s=[[5,9]],hits_s=[1,4,9,12])
        r = measure(pred,row)
        self.assertEqual((r['hits'],r['calls'],r['matched_100']),(2,2,2))
        self.assertEqual((r['rallies'],r['split'],r['endpoints'],r['removed_live_s']),(1,1,2,2))
        self.assertFalse(self.state['clips']['x']['done'])
        self.assertEqual(len(self.state['clips']['x']['marks']),5)

    def test_require_explicit_draft_and_revision(self):
        for override in (dict(revision=3),dict(initial={}),dict(exclude_frames=dict(x=[[6,16]]))):
            with self.assertRaises(ValueError):
                labels_for(self.clips,self.state,dict(self.policy,**override))
