import unittest

from benchmarks.recovery.score_selector import separated
from snufspin.contact_windows import ContactScores, refine


CLOCK = [i/60 for i in range(210)]


def signals(peak=1.3, swing=1.3, strength=.95, masked=.9, side=0):
    motion = [[[0., 0.], [0., 0.]] for _ in CLOCK]
    motion[round(swing*60)][side] = [strength, masked]
    ball = [[0.] for _ in CLOCK]
    ball[round(peak*60)] = [.8]
    return dict(times_s=CLOCK, motion=motion, video_sha256='video', id='a',
                frames=dict(id='a', classes=['hit'], frame_times_s=CLOCK, probabilities=ball))


def scores(**kwargs):
    return ContactScores(signals(**kwargs), 'video', CLOCK, 'a')


def shot(key, times, x=-5):
    camera = dict(position_m=[x, 5, 2], image_size_px=[1920, 1080])
    return dict(id=key, input=dict(duration_s=times[-1], camera=camera,
                                   detections=[dict(time_s=t, pixel=[500, 400]) for t in times]))


def events(*times):
    return dict(id='a', hits=[dict(id=str(i), time_s=t, direction='incoming_to_far')
                              for i, t in enumerate(times)])


PERSON = dict(visible=True, box_xyxy_px=[450, 380, 550, 570])
POSE = [dict(near=[PERSON], far=[]) for t in CLOCK]


class ContactWindowsTest(unittest.TestCase):
    def test_frame_alignment_and_recording(self):
        for kw in [dict(id='b'), dict(video_sha256='other'), dict(times_s=[1, 1]), dict(times_s=CLOCK[10:]),
                   dict(motion=[]), dict(frames=dict(signals()['frames'], frame_times_s=CLOCK[1:]))]:
            with self.assertRaises(ValueError):
                ContactScores(dict(signals(), **kw), 'video', CLOCK, 'a')

    def test_retime_requires_same_side_agreement_and_preserves_centered_peaks(self):
        for kw in [dict(side=1), dict(masked=.2), dict(peak=2.), dict(peak=1., swing=1.12)]:
            self.assertIsNone(scores(**kw).adjust(1., 0))
        self.assertAlmostEqual(scores().adjust(1., 0)['time_s'], 1.3)
        row = shot('0', [.1, .2, .4, .6], x=28)
        self.assertFalse(refine(events(1.), [row], scores(), None)[2])
        self.assertTrue(refine(events(1.), [row], scores(side=1), None)[2])

    def test_retime_clips_previous_shot_without_shifting_pixels(self):
        calls = events(.1, 1.)
        rows = [shot('0', [.1, .2, .6, .85]), shot('1', [.1, .25, .5])]
        changed, windows, edits = refine(calls, rows, scores(peak=.7, swing=.7), None)
        self.assertEqual(len(edits), 1)
        self.assertEqual(changed['hits'][1]['time_s'], .7)
        self.assertEqual(windows[0]['input']['duration_s'], .2)
        self.assertAlmostEqual(windows[1]['input']['detections'][0]['time_s'], .4)
        self.assertEqual(rows[0]['input']['duration_s'], .85)
        self.assertEqual(calls['hits'][1]['time_s'], 1.)

    def test_refuse_overlaps_and_edits_that_empty_a_window(self):
        rows = [shot('0', [.1, .2, .6]), shot('1', [.1, .2])]
        with self.assertRaises(ValueError):
            refine(events(.5, 1.), rows, scores(), None)
        self.assertFalse(refine(events(.1, 1.), rows, scores(), None)[2])
        self.assertFalse(refine(events(1., 1.6), [shot('0', [.35, .5]), rows[1]], scores(), None)[2])

    def test_restart_after_gap_needs_local_player_and_dense_departure(self):
        rows = [shot('0', [.1, .2] + [1+i/60 for i in range(20)])]
        s = scores(peak=1.3, strength=0)
        self.assertFalse(refine(events(.4), rows, s, None)[2])
        hits, windows, edits = refine(events(.4), rows, s, POSE)
        self.assertEqual(edits[0]['reason'], 'restart')
        self.assertEqual(hits['hits'][1]['id'], windows[1]['id'])
        self.assertAlmostEqual(windows[1]['input']['detections'][0]['time_s'], .1)
        self.assertEqual(windows[0]['input']['duration_s'], .2)
        sparse = shot('0', [.1, .2, 1., 1.25])
        self.assertFalse(refine(events(.4), [sparse], s, POSE)[2])

    def test_high_reversal_needs_both_segments_and_no_ground_bounce(self):
        times = [i/60 for i in range(1, 105) if abs(i-60) > 2]
        row = shot('0', times)
        for d in row['input']['detections']:
            dt = d['time_s'] - 1
            d['pixel'] = [500+200*abs(dt), 370+100*dt]
        s = scores(peak=1.3, strength=0)
        hits, windows, edits = refine(events(.3), [row], s, POSE)
        self.assertEqual([c['reason'] for c in edits], ['reversal'])
        self.assertAlmostEqual(hits['hits'][1]['time_s'], 1.3)
        self.assertEqual(sum(len(r['input']['detections']) for r in windows), len(times))
        for d in row['input']['detections']:
            d['pixel'][1] = 550-100*abs(d['time_s']-1)
        self.assertFalse(refine(events(.3), [row], s, POSE)[2])

    def test_separation_requires_adjacent_calls_in_same_live_interval(self):
        self.assertEqual(separated([1., 1.5, 2., 3., 4.], [1., 2., 3., 4.], [[2.2, 2.5]]), (2, 1))
        self.assertEqual(separated([1., 1.02, 2.], [1.02, 2.], []), (1, 1))
