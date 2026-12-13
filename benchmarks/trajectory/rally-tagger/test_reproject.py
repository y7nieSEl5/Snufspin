import unittest

from reproject import distinct, choose, motion, queries, project
from collections import Counter


class ReprojectionTest(unittest.TestCase):
    def test_overlapping_windows_are_not_competing_tracks(self):
        blobs = [[40, 20, 3], [41, 21, 5], [10, 10, 1], [-1, 1, 8]]
        self.assertEqual(distinct(blobs, [64, 64]), [[41, 21, 5], [10, 10, 1]])

    def test_choose_can_abstain_or_reverse_score_order(self):
        blobs = [[40, 10, 7], [10, 10, 5]]
        self.assertEqual(choose(blobs, [40, 10], [12, 10]), [10, 10])
        self.assertIsNone(choose(blobs, [40, 10], [41, 10]))
        self.assertIsNone(choose(blobs, None, [50, 50]))
        self.assertIsNone(choose(blobs, [40, 10], None))

    def test_leave_out_on_shot_clock(self):
        times = [12+i*.02 for i in range(11)]
        points = [dict(time_s=i*.02, pixel=[i+20, 30]) for i in range(11)]
        points[5]['pixel'] = [60, 30]
        blobs = [[[*p['pixel'], 7]] for p in points]
        blobs[5].append([25, 30, 5])
        data = dict(camera=dict(image_size_px=[100, 100]), detections=points, duration_s=.20)
        (q, info), = queries(dict(id='x', input=data), 12, times, blobs, Counter())
        self.assertNotIn(points[5], q['input']['detections'])
        self.assertEqual(q['input']['score_frames'], [dict(frame=5, time_s=.1)])
        self.assertAlmostEqual(info[-1][0], 25)
        self.assertIsNone(motion(points[:1], points[6:], .1))

    def test_projection(self):
        camera = dict(position_m=[1, 0, 0], world_to_camera=[[1,0,0],[0,1,0],[0,0,1]],
                      focal_px=[100,100], principal_px=[50,60])
        self.assertEqual(project(camera, [2, 2, 10]), [60, 80])
        self.assertIsNone(project(camera, [2, 2, -1]))
