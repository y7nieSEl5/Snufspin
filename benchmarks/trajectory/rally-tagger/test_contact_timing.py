import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from contact_sequence import contacts
from test_shot_attributes import sample

if importlib.util.find_spec("torch"):
    import torch

    from contact_timing import PAD, additions, load_timing, rescue_score
    from stroke_net import mirror
    from timing_replay import measure
    from train_contact_timing import examples


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional timing recovery")
class TimingTests(unittest.TestCase):
    def test_bundle_and_mirror(self):
        net = load_timing(Path(__file__).with_name("timing-ensemble.npz"))
        x = torch.randn(2, 33, 27)
        with torch.inference_mode():
            self.assertEqual(net(x).shape, (2, 13))
            torch.testing.assert_close(net(x), net(mirror(x)))

    def test_only_original_peak_times(self):
        track, _, dense = sample()
        frame = {
            "id": track["id"],
            "frame_times_s": track["frame_times_s"],
            "classes": ["hit", "bounce", "net"],
            "probabilities": [[0, 0, 0]] * 31,
        }
        ratings = [(0.1, 0.77), (0.31, 0.4), (0.60, 0.41), (0.80, 0.39)]

        def net(x):
            self.assertEqual(len(x), 4)
            self.assertTrue(torch.all(x[2:, :, -3:] == 0))
            z = torch.zeros((len(x), 13))
            z[:, PAD + 1] = 4
            z[:, PAD] = torch.tensor([3.0, 2.0, 3.0, 2.0])
            return z

        with patch("contact_sequence.predict", return_value=ratings):
            base = contacts(track, frame, {})
            self.assertEqual(base, [ratings[0]])
            self.assertEqual(base, contacts(track, frame, {}, timing_model=net))
            empty = dict(dense, frames=[], timestamps_s=[])
            self.assertEqual(
                base, contacts(track, frame, {}, timing_model=net, timing_players=empty)
            )
            result = contacts(track, frame, {}, timing_model=net, timing_players=dense)
            self.assertEqual(result, base + [(0.60, 1.0)])
            with self.assertRaises(ValueError):
                contacts(track, frame, {}, timing_model=net, timing_players=dict(dense, id="wrong"))

    def test_both_passes_must_agree(self):
        z = np.zeros((2, 13))
        z[:, PAD] = [5, 0.1]
        people = [("a", "near", z), ("b", "far", z[::-1])]
        self.assertLess(rescue_score(people, 0.49), 0.85)
        z[:, PAD] = 4
        z[0, PAD + 3] = 6
        self.assertIsNone(rescue_score(people, 0.49))
        self.assertEqual(additions([(1, 0.88), (1.2, 0.91), (2, 0.84)]), [(1.2, 0.91)])

    def test_one_to_one_and_uninterrupted_intervals(self):
        ref = {
            "truth": [1, 2, 3, 4],
            "unknown_s": [],
            "approx_s": [],
            "live_s": [[0, 3.2], [3.9, 5]],
        }
        r = measure(ref, [(1, 0.8), (2, 0.3), (3, 0.9), (4, 0.7)], [(2, 0.9), (2.5, 0.87)])
        self.assertEqual(r["recovery"]["new_unmatched"], 1)
        self.assertEqual(r["timing"]["intervals"], 2)
        self.assertEqual(r["timing"]["separated"], 1)
        with self.assertRaises(ValueError):
            examples(Path("."), ["t2"])
