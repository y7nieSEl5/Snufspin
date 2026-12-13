import unittest

from caltennis_batch import supervise


class VerifiedOnsets(unittest.TestCase):
    def test_mask_missing_and_uncertain(self):
        times = [i / 60 for i in range(7)]
        samples = [dict(time_s=times[i]) for i in (0, 2, 3, 4, 5, 6)]
        supervise(samples, [dict(kind="hit", frame=1, onset=3), dict(kind="hit", frame=5),
                            dict(kind="hit", frame=6, onset=6, uncertain=True)], times)
        self.assertEqual([s.get("verified_onset") for s in samples],
                         [None, False, True, False, None, None])
        self.assertAlmostEqual(samples[2]["onset_offset_s"], 2/60)

    def test_crossing_another_hit(self):
        with self.assertRaises(ValueError):
            supervise([dict(time_s=1)], [dict(kind="hit", frame=0, onset=1),
                                         dict(kind="hit", frame=1)], [0, 1])
