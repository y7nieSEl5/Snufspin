import unittest
from quiet_intervals import quiet_core


class Quiet(unittest.TestCase):
    def setUp(self):
        self.row = dict(id='x',video_sha256='sha',frame_times_s=list(range(30)),
                        samples=[dict(pixel=[0,0],time_s=i) for i in range(10)],
                        camera=dict(image_size_px=[1920,1080]))
        self.events = ([dict(time_s=1)],[])

    def test_protect_both_detectors(self):
        result = quiet_core(self.row,self.row,self.events,([dict(time_s=16)],[]),[])
        self.assertEqual(result['remove_s'],[[6,11],[21,27.5]])
        self.assertEqual(result['hits_s'],[1])
        self.assertEqual(quiet_core(self.row,self.row,self.events,([],[]),[[7,8]])['remove_s'],[])

    def test_sparse_fallback_and_identity(self):
        sparse = dict(self.row,samples=[])
        result = quiet_core(self.row,sparse,self.events,([],[]),[])
        self.assertEqual(result['remove_s'],[[3.5,30]])
        with self.assertRaises(ValueError):
            quiet_core(self.row,dict(sparse,video_sha256='other'),self.events,([],[]),[])
