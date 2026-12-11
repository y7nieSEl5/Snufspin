import unittest

from score_spot_events import first_hits, inside, native_events


class SpotEventsTest(unittest.TestCase):
    def test_mask_is_half_open(self):
        mask = [(1, 2), (3, 4)]
        self.assertFalse(inside(.999, mask))
        self.assertTrue(inside(1, mask))
        self.assertFalse(inside(2, mask))
        self.assertTrue(inside(3, mask))
        self.assertFalse(inside(4, mask))

    def test_opening_hits_use_reviewed_live_spans(self):
        self.assertEqual(first_hits([2, 5, 10, 12], [(0, 1), (6, 9)], 13),
                         [(True, 2, 2), (True, 10, 10)])
        self.assertEqual(first_hits([2, 5], [(6, 9)], 13), [(False, 0, 2)])

    def test_native_events_use_the_retained_source_frame_clock(self):
        e = {"label": "near_court_serve", "frame": 1, "score": .8}
        (row,) = native_events([e], [0, .015, .032, .049, .067])
        self.assertEqual((row["kind"], row["source_frame"], row["time_s"]), ("serve", 2, .032))
        with self.assertRaises(ValueError):
            native_events([e, e], [0, .015, .032, .049, .067])
        with self.assertRaises(ValueError):
            native_events([dict(e, frame=2)], [0, .015, .032, .049, .067])
