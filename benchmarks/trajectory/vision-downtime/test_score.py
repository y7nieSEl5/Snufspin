import unittest

from collect import foreground
from score import score, states, union


class DowntimeTests(unittest.TestCase):
    def test_union_clips_and_counts_overlapping_windows_once(self):
        self.assertEqual(union([(2, 4), (-2, 1), (.5, 1.5), (4, 12)], 6), [[0., 1.5], [2, 6]])
        with self.assertRaises(ValueError):
            union([(2, float("nan"))], 6)

    def test_adjacent_pauses_are_one_contiguous_interval(self):
        self.assertEqual(list(states([[0, 1], [1, 2], [4, 5]], 5)),
                         [("downtime", 0., 2), ("live", 2, 4), ("downtime", 4, 5)])

    def test_empty_output_loses_all_play_and_ties_do_not_win(self):
        records = {"a": dict(duration_s=8, downtime_s=[[0, 2]], live_s={"empty": [], "half": [[1, 5]]})}
        empty, _, half, _ = score(records)
        self.assertEqual(empty["live_fraction"], 0.)
        self.assertEqual(empty["downtime_fraction"], 1.)
        for state in ("live", "downtime"):
            self.assertEqual(half[state + "_fraction"], .5)
            self.assertEqual(half[state + "_majorities"], 0)

    def test_pool_seconds_and_reject_missing_clips(self):
        records = {"short": dict(duration_s=1, downtime_s=[], live_s={"a": []}),
                   "long": dict(duration_s=9, downtime_s=[], live_s={"a": [[0, 9]]})}
        pooled = list(score(records))[-1]
        self.assertEqual(pooled["live_fraction"], .9)
        self.assertIsNone(pooled["downtime_fraction"])
        records["short"]["live_s"].clear()
        with self.assertRaises(ValueError):
            list(score(records))

    def test_spot_uses_any_event_and_breaks_argmax_ties_toward_background(self):
        frames = [[.5, .5, 0, 0, 0, 0, 0], [.99, 0, 0, 0, .01, 0, 0], [.4, 0, 0, 0, 0, 0, .6]]
        self.assertEqual(list(foreground(frames, "argmax")), [2])
        self.assertEqual(list(foreground(frames, "recall")), [0, 1, 2])
        with self.assertRaises(ValueError):
            list(foreground([[0.] * 7], "argmax"))
