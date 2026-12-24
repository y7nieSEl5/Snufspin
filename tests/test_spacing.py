from pathlib import Path
import unittest
from unittest.mock import patch

from benchmarks.recovery import spacing
from snufspin.video import Video


class GapProbes(unittest.TestCase):
    def test_multi_frame_interior_only_and_elapsed_time_cap(self):
        clock = [i/10 for i in range(16)]
        self.assertEqual(spacing.gap_frames(clock, {1, 3, 13}), set(range(4, 10)))

    def test_same_spacing_cannot_outvote_a_conflict(self):
        a, b = (100, 90), (800, 90)
        self.assertIsNone(spacing.agreement([[a]*5, [b]]))
        self.assertIsNone(spacing.agreement([[a, b], [a, b]]))
        self.assertEqual(spacing.agreement([[a]*5, [b], [b]]), b)

    def test_retry_only_unresolved_frames(self):
        requests = []

        def detect(keys):
            requests.extend(keys)
            return {k: [] if k == (1, 4) else [(13, 14)] for k in keys}

        retries = spacing.retry_gaps([0, 1], detect)
        self.assertEqual(requests, [(0, 2), (0, 4), (1, 2), (1, 4), (1, 7)])
        for frame in retries.values():
            self.assertEqual(spacing.agreement(spacing.groups_for(frame)), (13, 14))

    def test_allow_a_missed_image_but_never_emit_a_prediction(self):
        clock = tuple(i/60 for i in range(18))
        video = Video(Path('unused'), 128, 128, clock)
        crops = [[(40+2*i, 60)] if 4 <= i < 9 else [] for i in range(18)]
        def decode(_):
            for _ in clock:
                yield bytes(128*128*3)

        with patch.object(spacing, 'decode_bgr_frames', decode), patch.object(
                spacing, 'spots', side_effect=[[], [(36, 36)], [], []]):
            result = spacing.follow(video, set(range(4, 14)), crops)
        self.assertEqual(result, {10: (60, 60)})

    def test_follow_keeps_evidence_across_a_track_switch_in_a_separate_branch(self):
        video = Video(Path('unused'), 256, 128, tuple(i/60 for i in range(16)))
        crops = [[(40+2*i, 60)] if 4 <= i < 9 else [] for i in range(16)]
        crops[10] = [(209, 60)]
        original = {9: (210, 60)}
        targets = set(range(4, 12)) - original.keys()

        def decode(_):
            for _ in video.timestamps_s:
                yield bytes(256*128*3)

        with patch.object(spacing, 'decode_bgr_frames', decode), patch.object(
                spacing, 'spots', return_value=[(36, 36)]):
            self.assertEqual(spacing.follow(video, targets, crops), {})
            extra = spacing.follow(video, targets, crops, original)
        self.assertEqual(extra, {9: (58, 60), 10: (60, 60), 11: (62, 60)})
        self.assertEqual(original, {9: (210, 60)})
        self.assertEqual(crops[10], [(209, 60)])

    def test_alternative_needs_two_supported_frames_and_sustained_extension(self):
        points = [(i*3, 50) for i in range(8)]
        crops = [[p] for p in points[:5]] + [[], [], []]
        extra = {i: points[i] for i in range(5, 8)}
        targets = set(range(8)) - {5}
        retries = {i: {2: [], 4: [], 7: []} for i in targets}

        def supported():
            runs = spacing.continued_runs(crops, targets, extra)
            return spacing.supported_runs(runs, targets, retries)

        retries[1][2] = [points[1]]*3
        self.assertEqual(supported(), {})
        retries[7][7] = [points[7]]
        self.assertEqual(supported(), dict(enumerate(points)))
        step_two = {j: {2: [points[j]]} for j in targets}
        runs = spacing.continued_runs(crops, targets, extra)
        self.assertEqual(spacing.supported_runs(runs, targets, step_two), supported())
        del extra[7]
        self.assertEqual(supported(), {})

    def test_replays_keep_baseline_and_treatments_separate(self):
        raw = {0: (10, 15)}
        base = dict(id='pilot', samples=[dict(time_s=0., pixel=[10, 15])])
        proposals = dict(branch={0: (90, 30)}, gaps={1: (12, 16)})
        branch, gaps = spacing.replay_rows(base, [0., .02], raw, proposals)
        self.assertEqual(branch['samples'][0]['pixel'], (90, 30))
        self.assertEqual(gaps['samples'][0]['pixel'], (10, 15))
        self.assertEqual(gaps['samples'][1]['time_s'], .02)
        self.assertEqual(base['samples'][0]['pixel'], [10, 15])
        with self.assertRaises(ValueError):
            list(spacing.replay_rows(base, [.01, .02], raw, proposals))
