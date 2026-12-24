import unittest

import numpy as np

from benchmarks.recovery.frontier import changes
from benchmarks.recovery.score import score
from snufspin.recovery import recover, weak_peaks


def sample():
    track = dict(width=640, height=360, timestamps_s=[i / 30 for i in range(13)],
                 source={"engine": "wasb-tennis"},
                 ball_track=[dict(frame=i, x_px=20*i, y_px=60, provenance="measured",
                                  confidence=None) for i in range(13) if i not in (5, 6, 7)])
    return track, [[] for _ in range(13)]


class RecoveryTest(unittest.TestCase):
    def test_weak_local_maxima_use_source_coordinates(self):
        heatmap = np.zeros((10, 10), np.float32)
        heatmap[1, 1:3] = [.125, .25]
        heatmap[8, 8] = .75
        affine = np.array([[2, 0, 5], [0, 3, 4]])
        self.assertEqual(weak_peaks(heatmap, affine), [(9, 7, .25)])

    def test_frozen_anchors_and_real_peaks_only(self):
        track, peaks = sample()
        peaks[4] = [(85, 62, .49)]
        peaks[5] = [(101, 61, .4), (102, 62, .3), (130, 62, .49)]
        peaks[6] = [(121, 60, .32)]
        result = recover(track, peaks)
        self.assertEqual(result["source"]["recovery"]["frames"], [5, 6])
        self.assertNotIn("recovery", track["source"])
        self.assertEqual(len(track["ball_track"]), 10)
        self.assertEqual(result["ball_track"][4], track["ball_track"][4])
        self.assertEqual(result["ball_track"][5]["x_px"], 101)
        self.assertEqual(result["ball_track"][5]["confidence"], .4)
        self.assertEqual(result["ball_track"][5]["provenance"], "measured")
        self.assertEqual(recover(track, peaks, .45)["ball_track"], track["ball_track"])

    def test_long_gaps_and_unbracketed_peaks_are_skipped(self):
        track, peaks = sample()
        track["timestamps_s"] = [i / 8 for i in range(13)]
        track["ball_track"] = track["ball_track"][1:-1]
        for i in (0, 6, 12):
            peaks[i] = [(i * 20, 60, .49)]
        self.assertEqual(recover(track, peaks)["ball_track"], track["ball_track"])

    def test_invalid_floor_and_misaligned_input(self):
        track, peaks = sample()
        for threshold in (0, float("nan"), .51):
            with self.assertRaises(ValueError):
                recover(track, peaks, threshold)
        with self.assertRaises(ValueError):
            recover(track, peaks[:-1])

    def test_score_wrong_location_and_absence_separately(self):
        track, _ = sample()
        labels = {0: None, 1: (32, 60), 2: (53, 60), 5: (100, 60), 6: None}
        self.assertEqual(score(track, labels, 12),
                         dict(visible=3, absent=2, correct=1, wrong=1, false_alarm=1))

    def test_threshold_sweep_matches_full_decode_with_unreviewed_context(self):
        track, peaks = sample()
        peaks[5] = [(100, 60, .31), (98, 60, .15)]
        peaks[6] = [(122, 61, .19)]
        peaks[7] = [(140, 60, .43)]
        labels = {5: (100, 60), 7: None}
        deltas = list(changes(dict(track=track, peaks=peaks), labels))
        self.assertEqual(len(deltas), 4)
        for threshold in (.10, .15, .19, .22, .31, .43, .50):
            direct = score(recover(track, peaks, threshold), labels, 12)
            for key in ("correct", "wrong", "false_alarm"):
                self.assertEqual(sum(d[key] for t, d in deltas if t >= threshold), direct[key])
