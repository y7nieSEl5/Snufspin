import unittest
from tracklet_trial import link, moving_candidates


class Tracklets(unittest.TestCase):
    def test_motion_and_clutter(self):
        times = [i*.05 for i in range(400)]
        frames = [[[50,100,10]] for i in range(len(times))]
        for i in range(12):
            frames[i].append([200+i*6,80,2])
        moving = moving_candidates(times,frames,[1920,1080])
        self.assertFalse(any(moving[12:]))
        self.assertEqual(link(times,moving,[1920,1080]),{i:[200+i*6,80] for i in range(12)})

    def test_bridge_no_fabricated_points(self):
        times = [i*.05 for i in range(30)]
        seen = [0,1,2,3,10,11,12,13,25,26,27,28,29]
        data = [[[100,100+i*10,1]] if i in seen else [] for i in range(30)]
        self.assertEqual(sorted(link(times,data,[1920,1080])),seen)
        self.assertEqual(link(times,[[] for _ in times],[1920,1080]),{})

    def test_supplement_keeps_frozen_timestamp(self):
        from trial_report import supplement
        original = dict(hits_s=[1.,2.],video_sha256='a')
        extra = dict(hits_s=[1.05,1.5,1.98],video_sha256='a')
        self.assertEqual(supplement(original,extra)['hits_s'],[1.,1.5,2.])
        self.assertEqual(original['hits_s'],[1.,2.])
        with self.assertRaises(ValueError):
            supplement(original,dict(extra,video_sha256='b'))
