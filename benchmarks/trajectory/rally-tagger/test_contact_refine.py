import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from phase_contacts import infer

if importlib.util.find_spec("torch"):
    from contact_refine import refine


class TestFallback(unittest.TestCase):
    def test_no_pose_uses_original_selector(self):
        with patch("phase_contacts.contacts", return_value=[(1.0, 0.8)]) as original:
            self.assertEqual(infer({}, {}, {}, refinement="sequence"), [(1.0, 0.8)])
            original.assert_called_once_with({}, {}, {}, None)
        with self.assertRaises(ValueError):
            infer({}, {}, {}, refinement="invalid")


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class TestRefine(unittest.TestCase):
    def setUp(self):
        self.clock = np.arange(301) / 60
        self.times = self.clock[::2]
        self.motion = np.zeros((151, 2, 4))
        self.features = np.zeros((151, 12))
        self.phase = np.zeros((151, 3))
        self.calls = [(1.0, 0.7)]

    def run_selector(self, **kw):
        return refine(
            self.clock,
            self.times,
            self.calls,
            [(self.motion, self.features, self.phase)],
            **kw,
        )

    def swing(self, i, side):
        self.motion[i, side, :2] = 0.9
        self.features[i, 0] = 0.6
        self.phase[i, 0] = 0.8

    def test_opponent_and_ball_required(self):
        self.swing(75, 0)
        self.assertEqual(self.run_selector(), self.calls)
        self.swing(30, 0)
        self.assertEqual(self.run_selector(), self.calls)
        self.motion[30] = 0
        self.swing(30, 1)
        self.assertEqual(self.run_selector(recover=False), self.calls)
        self.assertEqual([t for t, p in self.run_selector()], [1.0, 2.5])
        self.motion[75, 0, 1] = 0
        self.assertEqual(self.run_selector(), self.calls)
        self.motion[75, 0, 1] = 0.9
        self.features[75, 0] = 0
        self.assertEqual(self.run_selector(), self.calls)

    def test_new_contacts_cannot_anchor_more(self):
        self.swing(30, 1)
        self.swing(75, 0)
        self.swing(120, 1)
        self.assertEqual([t for t, p in self.run_selector()], [1.0, 2.5])

    def test_preparation_and_spacing(self):
        self.swing(39, 0)
        self.phase[30, 2] = 1
        self.assertEqual(self.run_selector(), self.calls)
        self.motion[30, 0, :2] = 0.02
        self.assertEqual(self.run_selector(), [(1.3, 0.7)])
        self.calls.append((1.6, 0.6))
        self.assertEqual(self.run_selector(), self.calls)

    def test_small_move_is_bounded_and_snapped(self):
        self.swing(35, 0)
        self.motion[30, 0, :2] = 0.15
        self.assertEqual(self.run_selector(), [(1.05, 0.7)])

    def test_merge_requires_both_bounce_and_preparation(self):
        self.calls.append((1.25, 0.9))
        self.swing(38, 0)
        self.phase[30, 1] = 0.85
        self.assertEqual(self.run_selector(), self.calls)
        self.phase[30, 2] = 0.9
        self.assertEqual(self.run_selector(), [(76 / 60, 0.9)])
