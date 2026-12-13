import unittest

from frame_score import peaks, reference, reviewed, reviewed_interval


class FrameScoreTest(unittest.TestCase):
    def test_class_coverage_and_uncertain_marks(self):
        row = {
            "coverage_s": {"hit": [[0.0, 1.0]]},
            "events": [
                {"time_s": 0.25, "kind": "hit", "uncertain_s": 0.05},
                {"time_s": 0.7, "kind": "hit"},
                {"time_s": 0.8, "kind": "bounce"},
            ],
        }
        self.assertEqual(reference(row, "hit"), [0.7])
        self.assertFalse(reviewed(row, "hit", 0.28))
        self.assertFalse(reviewed(row, "bounce", 0.8))
        self.assertFalse(reviewed(row, "hit", 1.1))
        self.assertFalse(reviewed_interval(row, 0., 0.7))
        self.assertTrue(reviewed_interval(row, 0.7, 0.9))

    def test_peaks_are_class_specific_and_use_elapsed_time(self):
        row = {
            "frame_times_s": [0.0, 0.04, 0.09, 0.13, 0.40],
            "probabilities": [[0.8, 0.0, 0.0], [0.2, 0.0, 0.0], [0.9, 0.6, 0.0],
                              [0.2, 0.0, 0.0], [0.6, 0.0, 0.0]],
        }
        self.assertEqual(peaks(row, 0, 0.5), [(0.09, 0.9), (0.4, 0.6)])
        self.assertEqual(peaks(row, 1, 0.5), [(0.09, 0.6)])
