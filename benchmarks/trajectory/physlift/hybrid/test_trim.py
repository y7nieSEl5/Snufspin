import unittest

from trim_benchmark import measure
from trim_hits import select, windows


class TrimTest(unittest.TestCase):
    def test_gaps_and_edges(self):
        self.assertEqual(windows([15, 3, 7], 18, 1, 1, 2), [[0, 8], [14, 18]])
        self.assertEqual(windows([0, 10], 10, 2, 2, 0), [[0, 2], [8, 10]])
        self.assertEqual(windows([], 10, 2, 2, 0), [[0, 10]])

    def test_legacy(self):
        row = dict(hits_s=[1], threshold=.86)
        self.assertEqual(select(row, .86), [1])
        with self.assertRaises(ValueError):
            select(row, .4)
        row["hit_peaks"] = [(1, .9), (5, .4)]
        self.assertEqual(select(row, .4), [1, 5])

    def test_split_and_mask(self):
        row = (15, [2, 7], [(2, .8), (7, .5)], [(1, 8)], [(9, 11)])
        c, _ = measure(row, (.4, 1, 1, 0))
        self.assertEqual((c["kept"], c["intact"], c["missed"]), (2, 0, 0))
        self.assertEqual((c["retained"], c["dead"], c["removed"]), (4, 6, 6))

    def test_singletons(self):
        row = dict(hit_peaks=[(30, .86), (15, .859), (7.7, .40), (1, .41), (16, .39)])
        self.assertEqual(select(row, .4, .86, 6.7), [1, 7.7, 30])
        self.assertEqual(select(row, .4), [1, 7.7, 15, 30])
        toss = dict(hit_peaks=[(6.6, .649), (8.2, .993)])
        self.assertEqual(select(toss, .4, .86, 6.7), [6.6, 8.2])
        with self.assertRaises(ValueError):
            select(dict(hits_s=[1], threshold=.4), .4, .86, 6.7)
