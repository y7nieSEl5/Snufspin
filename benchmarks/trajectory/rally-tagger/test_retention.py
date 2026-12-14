import unittest
from retention import plan, evaluate


class Retention(unittest.TestCase):
    def setUp(self):
        self.row = dict(id='x',video_sha256='v',frame_times_s=list(range(20)),
                        camera=dict(image_size_px=[1920,1080]),
                        samples=[dict(time_s=i*.05,pixel=[1,1]) for i in range(10)])
        self.hits = [dict(time_s=4),dict(time_s=10)]
        self.labels = dict(video_sha256='v',interval_s=[0,20],live_s=[[3,12]],
                           downtime_s=[[0,3],[14,20]],unknown_s=[[12,14]],hits_s=[4,7,10])

    def test_missed_middle(self):
        pred = plan(self.row,self.hits,[])
        self.assertEqual(pred['remove_s'],[[12.5,20]])
        r = evaluate({'x':pred},{'x':self.labels})['total']
        self.assertEqual(r['live_retained'],1)
        self.assertEqual(r['missed_middle'],1)
        self.assertEqual(r['retained_endpoints'],2)
        self.assertEqual(r['removed_unknown_s'],1.5)
        self.assertAlmostEqual(r['dead_removed'],6/9)

    def test_motion_preserved(self):
        self.row['samples'] += [dict(time_s=16+i*.05,pixel=[10*i,1]) for i in range(5)]
        self.assertFalse(any(a<=16<b for a,b in plan(self.row,self.hits,[])['remove_s']))

    def test_fail_open(self):
        self.assertFalse(plan(self.row,[],[])['remove_s'])
        self.assertFalse(plan(dict(self.row,samples=[]),self.hits,[])['remove_s'])

    def test_unknown_and_mismatch(self):
        pred = plan(self.row,self.hits,[])
        with self.assertRaises(ValueError):
            evaluate({'x':pred},{'x':dict(self.labels,video_sha256='other')})
        labels = dict(self.labels,live_s=[],downtime_s=[],unknown_s=[[0,20]])
        r = evaluate({'x':pred},{'x':labels})['total']
        self.assertIsNone(r['live_retained'])
        self.assertEqual(r['hits'],0)

    def test_whole_and_split(self):
        pred = plan(self.row,self.hits,[])
        pred['remove_s'] = [[0,5],[8,9]]
        labels = dict(self.labels,live_s=[[3,5],[6,12]],unknown_s=[[5,6],[12,14]])
        r = evaluate({'x':pred},{'x':labels})['total']
        self.assertEqual((r['whole_lost'],r['split'],r['partial']),(1,1,1))
