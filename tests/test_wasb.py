import unittest

from snufspin.wasb import _selected_frames


class CandidateRecorder:
    def update(self, candidates):
        return list(candidates)


class WasbWindowTest(unittest.TestCase):
    def test_overlap_preserves_frame_indexes_and_flushes_tail(self):
        def detect(window):
            return [
                [] if frame == 2 else [(window[0], frame)]
                for frame in window
            ]

        frames = list(_selected_frames(range(5), 3, detect, CandidateRecorder()))
        self.assertEqual(frames, [
            (0, [(0, 0)]),
            (1, [(0, 1), (1, 1)]),
            (2, []),
            (3, [(1, 3), (2, 3)]),
            (4, [(2, 4)]),
        ])

    def test_short_clip_preserves_both_frame_indexes(self):
        def detect(window):
            self.fail("a two-frame clip has no complete window")

        frames = list(_selected_frames(range(2), 3, detect, CandidateRecorder()))
        self.assertEqual(frames, [(0, []), (1, [])])

    def test_candidate_sink_observes_before_selection_and_flushes(self):
        seen = {}
        def detect(window):
            return [[(i, window[0])] for i in window]
        rows = list(_selected_frames(range(4), 3, detect, CandidateRecorder(),
                                     lambda i, xs: seen.update({i: xs.copy()})))
        self.assertEqual(seen, dict(rows))
        self.assertEqual(seen[1], [(1, 0), (1, 1)])
        self.assertEqual(seen[3], [(3, 1)])

    def test_spaced_windows_keep_native_clock(self):
        def detect(window):
            return [[(window[0],i)] for i in window]
        rows = list(_selected_frames(range(8),3,detect,CandidateRecorder(),spacing=2))
        self.assertEqual([i for i,_ in rows],list(range(8)))
        self.assertEqual(rows[4][1],[(0,4),(2,4)])
        self.assertEqual(rows[7][1],[(3,7)])
        self.assertTrue(all(i==j for i,events in rows for _,j in events))
        with self.assertRaises(ValueError):
            list(_selected_frames(range(3),3,detect,CandidateRecorder(),spacing=0))
