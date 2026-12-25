import unittest

from benchmarks.stroke_review.prepare import pairs, prelabel
from benchmarks.stroke_review.review import resolve
from benchmarks.stroke_review.score import score


class StrokeReviewTest(unittest.TestCase):
    def test_no_point_inference_from_unknown_arrival(self):
        label = prelabel(dict(family='groundstroke', wing='backhand', incoming='unknown'))
        self.assertIsNone(label['start'])
        self.assertEqual(resolve(label)['family'], 'groundstroke')
        label['start'] = True
        self.assertEqual(resolve(label), dict(family='serve', wing=None, style='underarm'))
        self.assertEqual(label['family'], 'groundstroke')

    def test_serve_and_overhead(self):
        for style in ('flat', 'kick', 'slice', None):
            label = prelabel(dict(family='serve', style=style))
            self.assertTrue(label['start'])
            self.assertEqual(resolve(label)['style'], style)
        for family in ('overhead', 'volley'):
            label = prelabel(dict(family=family, wing='backhand'))
            self.assertEqual(resolve(label)['family'], family)
            with self.assertRaises(ValueError):
                resolve(dict(label, start=True))

    def test_mismatched_spin(self):
        with self.assertRaises(ValueError):
            resolve(prelabel(dict(family='serve', style='topspin')))

    def test_isolated_marks(self):
        hits = [dict(time_s=t) for t in (0, .08, 2, 3, 4)]
        self.assertEqual(pairs(hits, [.05, 2.01, 2.08, 3.2, 4.03]), {4: 4.03})

    def test_partial_labels(self):
        row = dict(status='valid', result=dict(wing='forehand'), prediction=dict(wing=None))
        rows = [row, dict(row, status='invalid'), dict(row, result=dict(wing=None)),
                dict(row, prediction=dict(wing='forehand'))]
        self.assertEqual(score(rows, 'wing')[:3], (2, 1, 1))
