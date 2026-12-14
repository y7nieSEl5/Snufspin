import unittest
from video_integrity import stalled, protect


class Integrity(unittest.TestCase):
    def test_stall_and_adjacent_cut(self):
        times = [i*.05 for i in range(101)]
        self.assertEqual(stalled(times,[25]*100),[])
        bad = stalled(times,[25]*40+[0]*20+[25]*40)
        self.assertEqual(len(bad),1)
        self.assertLessEqual(bad[0][0],2.)
        self.assertGreaterEqual(bad[0][1],3.)
        row = dict(duration_s=5.,remove_s=[[0,1],[1.5,2.2],[4,5]])
        result = protect(row,bad)
        self.assertEqual(result['keep_s'],[[1,4]])
        self.assertEqual(len(row['remove_s']),3)
        with self.assertRaises(ValueError):
            stalled(times,[])
