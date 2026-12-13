import unittest

from track_paths import associate
from weak_recovery import pick, weak_only


class Association(unittest.TestCase):
    def test_sustained_wrong_ball_can_lose_to_lower_mass(self):
        times = [i / 60 for i in range(20)]
        truth = {i: [100 + i*4, 200] for i in range(20)}
        frames = [[[*xy, 6]] for xy in truth.values()]
        selected = truth.copy()
        for i in range(7, 12):
            selected[i] = [120+i*3, 325]
            frames[i].append([*selected[i], 7])
        self.assertEqual(associate(times, frames, selected, [1920,1080]), truth)

    def test_no_forced_outlier_and_no_invented_point(self):
        times = [i / 60 for i in range(12)]
        frames = [[[20+i, 40, 5]] for i in range(12)]
        frames[4] = []
        frames[8] = [[300, 500, 10]]
        old = {i: p[0][:2] for i, p in enumerate(frames) if p}
        result = associate(times, frames, old, [1920,1080])
        self.assertNotIn(4, result)
        self.assertNotIn(8, result)
        self.assertEqual(len(result), 10)

    def test_reset_across_downtime(self):
        points = {0: [5,5], 1: [6,6], 2: [1100, 550]}
        frames = [[[*p, 2]] for p in points.values()]
        self.assertEqual(associate([0,.02,1], frames, points, [1920,1080]), points)


class WeakPeaks(unittest.TestCase):
    def test_duplicate_and_disagreeing_predictions(self):
        candidates = weak_only([[2, 4, .45], [18, 40, .21]], [[3, 5, 6]])
        self.assertEqual(candidates, [[18, 40, .21]])
        self.assertEqual(pick(candidates, [18, 39], None, [19, 41]), [18, 40])
        self.assertIsNone(pick(candidates, [18, 39], None, [19, 65]))
        self.assertIsNone(pick(candidates, [18, 39], [20, 40], [19, 41]))
        self.assertIsNone(pick(candidates, None, None, [19, 41]))
