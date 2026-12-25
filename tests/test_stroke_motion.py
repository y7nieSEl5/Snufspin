import importlib.util
import unittest

if importlib.util.find_spec('torch'):
    from benchmarks.stroke_review.motion import target, features
    from benchmarks.stroke_review.metrics import metrics


@unittest.skipUnless(importlib.util.find_spec('torch'), 'optional torch benchmark')
class StrokeMotionTest(unittest.TestCase):
    def test_positive_only_batch(self):
        label = dict(family='groundstroke', wing=None, start=None, style='flat')
        row = dict(status='valid', label=label)
        self.assertEqual(target(row), dict(family='groundstroke', wing=None, start=False))
        label['start'] = True
        self.assertEqual(target(row), dict(family='groundstroke', wing=None, start=True))
        self.assertIsNone(target(dict(row, needs_timing_review=True)))
        self.assertIsNone(target(dict(row, status='uncertain')))

    def test_missing_skeleton(self):
        x, c = features(dict(timestamps_s=[], frames=[]),
                        dict(time_s=1., direction='incoming_to_far'),
                        dict(camera=dict(world_to_camera=[[0, -1, 0]]), detections=[]),
                        2., 'bounced')
        self.assertEqual(x.shape, (41, 27))
        self.assertFalse(x.any())
        self.assertEqual(c, [.4, 1., 0., 0., 0.])

    def test_abstentions_and_missing_truth(self):
        rows = [dict(truth=dict(start=a), model=dict(start=p)) for a, p in
                [(True, True), (False, None), (False, False), (None, True)]]
        m = metrics(rows, 'start', 'model')
        self.assertEqual((m['n'], m['answered'], m['correct']), (3, 2, 2))
        self.assertAlmostEqual(m['macro_f1'], (1 + 2/3)/2)
