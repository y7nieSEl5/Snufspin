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

    def test_export_precedes_online_gate_and_includes_tail(self):
        captured = {}

        class Gate:
            def update(self, candidates):
                return candidates[:1]

        selected = list(_selected_frames(range(4), 3, lambda window: [[window[0]]] * 3,
                                         Gate(), lambda i, group: captured.update({i: list(group)})))
        self.assertEqual(captured, {0: [0], 1: [0, 1], 2: [0, 1], 3: [1]})
        self.assertEqual(selected, [(0, [0]), (1, [0]), (2, [0]), (3, [1])])

    def test_short_clip_preserves_both_frame_indexes(self):
        def detect(window):
            self.fail("a two-frame clip has no complete window")

        frames = list(_selected_frames(range(2), 3, detect, CandidateRecorder()))
        self.assertEqual(frames, [(0, []), (1, [])])

    def test_spaced_windows_share_work_and_handle_both_edges(self):
        from snufspin.wasb import _spaced_windows
        jobs = list(_spaced_windows(range(9), 9, [(0, 2), (4, 2), (4, 2), (8, 2), (4, 4)]))
        self.assertEqual([(ids, step) for ids, step, _ in jobs], [
            ((0, 2, 4), 2), ((2, 4, 6), 2), ((4, 6, 8), 2), ((0, 4, 8), 4)])
        for ids, _, frames in jobs:
            self.assertEqual(ids, frames)
        self.assertEqual(list(_spaced_windows(range(3), 3, [(1, 2)])), [])

    def test_spaced_windows_validate_frame_and_step(self):
        from snufspin.wasb import _spaced_windows
        for request in [(-1, 2), (5, 2), (4, 1), (0, 2.5)]:
            with self.assertRaises(ValueError):
                list(_spaced_windows(range(5), 5, [request]))
