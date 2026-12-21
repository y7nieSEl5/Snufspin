from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from snufspin.select_shots import prepare, select, write_rows
from snufspin.swing_recovery import (_follow, _gap_return, _insert, departure, measurements,
                                      proposals, recover, spots)


def flight(vy=-300):
    return [(i, t, 200+250*t, 150+vy*t+200*t*t)
            for i in range(2, 34) for t in [i/60]]


class SwingRecoveryTest(unittest.TestCase):
    def test_local_peak_requires_same_visible_player_and_clearance(self):
        clock = np.arange(60)/60
        times = clock[::2]
        person = dict(track_id='p', visible=True)
        players = [dict(near=[person], far=[]) for _ in clock]
        scores = np.zeros(len(times))
        scores[14:17] = [.31, .5, .5]
        swings = dict(p=scores, other=scores)

        def scan(side, hits):
            return list(proposals(times, swings, clock, players, side, hits))

        self.assertEqual(scan('near', []), [(.5, .5, person)])
        self.assertEqual(scan('far', []), [])
        self.assertEqual(scan('near', [dict(time_s=.6)]), [])
        with self.assertRaises(ValueError):
            list(proposals(times, dict(p=[.8]), clock, players, 'near', []))

    def test_one_measurement_per_frame_and_no_invented_points(self):
        points = [v for v in flight() if v[0] != 9 for _ in range(2)]
        audit = {}
        obs = departure(points, (200, 150), 100, [(210, 165, .9)], audit)
        np.testing.assert_allclose(obs, points[::2])
        self.assertEqual(audit['fit_frames'] + audit['check_frames'], len(obs))

    def test_validation_cannot_be_replaced_by_duplicate_spots(self):
        train = [p for p in flight() if p[0] % 4 or p[0] == 4]
        train += [flight()[2]]*10
        train.sort()
        audit = {}
        self.assertIsNone(departure(train, (200, 150), 100, [(200, 160, .9)], audit))
        self.assertEqual(audit['check_frames'], 1)
        self.assertEqual(audit['reason'], 'no_confirmation')

    def test_rolling_or_distant_ball_does_not_confirm_swing(self):
        rolling = [(i, t, x, 150) for i, t, x, _ in flight()]
        for path, wrist in [(rolling, (200, 160, .9)), (flight(), (300, 160, .9)),
                            (flight(), (200, 160, .1))]:
            self.assertIsNone(departure(path, (200, 150), 100, [wrist], {}))

    def test_crossing_requires_separation_and_independent_motion(self):
        def search(right, joint=None, hide_checks=False):
            players = [dict(near=[], far=[]) for _ in range(34)]
            for i, _, x, y in flight():
                joints = [[0, 0, 0]] * 17
                if joint is not None:
                    joints[joint] = [x+2, y-2, .9]
                edge = 400 if hide_checks and i % 4 == 0 else right
                person = dict(visible=True, track_id='p', box_xyxy_px=[180, 20, edge, 165],
                              keypoints=joints)
                players[i]['far'].append(person)
            audit = {}
            path = departure(flight(), (200, 150), 100, [(210, 165, .9)], audit, players)
            return path, audit

        path, audit = search(285)
        np.testing.assert_allclose(path, flight())
        self.assertGreater(audit['inside_fit_frames'], 0)
        self.assertEqual(search(400)[1]['reason'], 'no_separation')
        self.assertEqual(search(285, hide_checks=True)[1]['reason'], 'no_confirmation')
        for joint in (9, 10, 15, 16):
            self.assertEqual(search(285, joint)[1]['reason'], 'limb_motion')

    def test_retry_does_not_trim_a_retained_window(self):
        hits = [dict(id='old', time_s=0.)]
        rows = [dict(id='old', input=dict(duration_s=1.2))]
        obs = np.array(flight())
        obs[:, 0] += 60
        self.assertIsNone(_insert(hits, rows, np.arange(180)/60, obs, 1., 'far', 'new', retry=True))
        self.assertEqual(rows[0]['input']['duration_s'], 1.2)
        self.assertEqual(len(hits), 1)

    def test_clipping_preserves_clock_and_flips_camera_direction(self):
        clock = np.arange(180)/60
        hits = [dict(id='old', time_s=.1)]
        detections = [dict(time_s=t, pixel=[0, 0]) for t in [.1, .4, 1.3]]
        rows = [dict(id='old', input=dict(camera={}, detections=detections, duration_s=1.3))]
        obs = np.array(flight())
        obs[:, 0] += 60
        start = _insert(hits, rows, clock, obs, 1., 'near', 'new')
        self.assertEqual(hits[1]['direction'], 'incoming_to_far')
        self.assertEqual(rows[0]['input']['detections'], detections[:2])
        for d, (i, _, x, y) in zip(rows[1]['input']['detections'], obs, strict=True):
            self.assertAlmostEqual(start+d['time_s'], clock[int(i)])
            self.assertEqual(d['pixel'], [x, y])
        self.assertIsNone(_insert(hits, rows, clock, obs, 1., 'near', 'duplicate'))
        self.assertEqual(len(rows), 2)

    def test_gap_split_excludes_the_unrelated_restart_before_contact(self):
        hits = [dict(id='old', time_s=.1)]
        points = [dict(time_s=t, pixel=[0, 0]) for t in [.1, .4, .9, 1.3]]
        rows = [dict(id='old', input=dict(camera={}, detections=points, duration_s=1.3))]
        obs = np.array(flight())
        obs[:, 0] += 60
        start = _insert(hits, rows, np.arange(180)/60, obs, 1., 'far', 'new', gap_end=1.)
        self.assertGreater(start, 1.)
        self.assertEqual(hits[0]['trimmed_for_return'], 'new')
        self.assertEqual(rows[0]['input']['detections'], points[:2])

    def test_cannot_destroy_previous_shot(self):
        hits = [dict(id='old', time_s=.1)]
        rows = [dict(id='old', input=dict(detections=[dict(time_s=.2), dict(time_s=1.3)], duration_s=1.3))]
        obs = np.array(flight())
        obs[:, 0] += 60
        self.assertIsNone(_insert(hits, rows, np.arange(180)/60, obs, 1., 'far', 'new'))
        self.assertEqual(len(hits), 1)
        self.assertEqual(len(rows[0]['input']['detections']), 2)
        hits[0]['time_s'] = 1.5
        self.assertIsNone(_insert(hits, rows, np.arange(180)/60, obs, 1., 'near', 'new'))
        self.assertEqual(len(hits), 1)

    def test_unconfirmed_depth_keeps_hit_and_pixels_without_metrics(self):
        clock = [i/60 for i in range(40)]
        empty = [[] for _ in clock]
        cache = (clock, empty, empty, None, None)
        event = dict(id='x', time_s=0., direction='incoming_to_near', source='native_swing')
        camera = dict(image_size_px=[640, 480], position_m=[-5, 5, 2])
        detections = [dict(time_s=t, pixel=[x, y]) for _, t, x, y in flight()]
        row = dict(id='x', input=dict(camera=camera, duration_s=.6, detections=detections))
        with patch('snufspin.select_shots.trajectories') as decode:
            trial = prepare(row, event, cache)
            decode.assert_not_called()
        fit = dict(id='0_original', method='one_arc_spline', refined_bounce_s=None,
                   samples=[dict(time_s=t, position_m=[23-20*t, 5, 1]) for t in clock],
                   incoming_span_s=[0, .6], speed_kmh=72.)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_rows(root/'fits.jsonl', [fit, dict(id='0_check_original', method='unresolved')])
            select([trial], root, dict(hits=[event]))
            self.assertEqual(json.loads((root/'events.jsonl').read_text())['hits'], [event])
            self.assertEqual(json.loads((root/'shots.jsonl').read_text()), row)
            result = json.loads((root/'physics.jsonl').read_text())
            self.assertEqual(result['reason'], 'unconfirmed_swing_fit')
            self.assertIsNone(result['speed_kmh'])

    def test_incompatible_short_prefix_keeps_contact_without_speed(self):
        clock = [i/60 for i in range(13)]
        empty = [[] for _ in clock]
        camera = dict(image_size_px=[640, 480], position_m=[-5, 5, 2])
        event = dict(id='old', time_s=0., direction='incoming_to_far', trimmed_for_return='new')
        points = [dict(time_s=t, pixel=[200+t*50, 150]) for t in clock]
        row = dict(id='old', input=dict(camera=camera, duration_s=.2, detections=points))
        trial = prepare(row, event, (clock, empty, empty, None, None))
        fit = dict(id='0_original', method='one_arc_spline', refined_bounce_s=None,
                   samples=[dict(time_s=t, position_m=[19+10*t, 5, 1]) for t in clock],
                   incoming_span_s=[0, .2], speed_kmh=36.)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_rows(root/'fits.jsonl', [fit, dict(id='0_check_original', method='unresolved')])
            select([trial], root, dict(hits=[event]))
            self.assertEqual(json.loads((root/'events.jsonl').read_text())['hits'], [event])
            result = json.loads((root/'physics.jsonl').read_text())
            self.assertEqual(result['reason'], 'unconfirmed_prefix_fit')
            self.assertIsNone(result['speed_kmh'])
            self.assertNotIn('review_only', result['classification'])


@unittest.skipUnless(find_spec('cv2'), 'requires video support')
class NativeVideoTest(unittest.TestCase):
    def test_static_spots_excluded_and_moving_spots_retained_for_fitting(self):
        blank = np.zeros((80, 80, 3), np.uint8)
        bright = blank.copy()
        bright[36:41, 36:41] = [30, 240, 200]
        self.assertFalse(list(spots(bright, bright, bright)))
        self.assertIn((38, 38), list(spots(blank, bright, blank)))
        clock = np.arange(30)/60
        with patch('cv2.VideoCapture') as cap:
            cap.read.side_effect = [(True, bright if i == 12 else blank) for i in range(30)]
            self.assertEqual(list(measurements(cap, clock, 0, (40, 40), 30, 1)),
                             [(12, .2, 38, 38)])

    def test_extension_stops_at_gap_and_respects_next_contact(self):
        blank = np.zeros((400, 480, 3), np.uint8)
        clock = np.arange(120)/60
        obs = np.array(flight())
        frames = []
        for i in range(30, 70):
            im = blank.copy()
            if i < 40 or i >= 52:
                t = i/60
                x, y = round(200+250*t), round(150-300*t+200*t*t)
                im[y-2:y+3, x-2:x+3] = [30, 240, 200]
            frames.append((True, im))
        for stop, last in [(2., 39), (37/60, 36)]:
            with patch('cv2.VideoCapture') as video:
                video.read.side_effect = frames
                result = _follow(video, clock, obs, 100, 0., stop)
                self.assertEqual(result[-1, 0], last)

    def test_gap_search_requires_an_incoming_hit_and_two_points_at_one_wrist(self):
        scores = Mock()
        scores.peak.return_value = (1., .7)
        scores.swing_peak.return_value = .8
        person = dict(box_xyxy_px=[165, 100, 204, 200],
                      keypoints=[[0, 0, 0]]*9 + [[100, 152, .9], [201, 152, .9]])
        hits = [dict(time_s=0., direction='incoming_to_far')]
        points = [dict(time_s=t, pixel=[x, 150]) for t, x in [(.3, 400), (1., 600), (1.06, 220), (1.1, 240)]]
        shots = [dict(input=dict(camera=dict(position_m=[-4, 5, 2]), detections=points))]

        def eligible():
            return _gap_return(1., person, hits, shots, 'far', scores)

        self.assertTrue(eligible())
        points[-1]['pixel'][0] = 100
        self.assertFalse(eligible())
        points[-1]['pixel'][0] = 240
        points[0]['time_s'] = .8
        self.assertFalse(eligible())
        points[0]['time_s'] = .3
        scores.swing_peak.return_value = None
        self.assertFalse(eligible())
        scores.swing_peak.return_value = .8
        hits[0]['direction'] = 'incoming_to_near'
        self.assertFalse(eligible())
        hits[0]['direction'] = 'incoming_to_far'
        scores.peak.return_value = (1., .4)
        self.assertFalse(eligible())

    def test_retry_only_reopens_rejected_gap_and_validates_weak_peak(self):
        import cv2

        clock = np.arange(180)/60
        scores = Mock(clock=clock, times=clock[::2])
        scores.peak.return_value = (1., .7)
        person = dict(track_id='p', visible=True, box_xyxy_px=[165, 100, 204, 200],
                      keypoints=[[0, 0, 0]]*10 + [[201, 152, .9]] + [[0, 0, 0]]*6)
        players = [dict(near=[], far=[person]) for _ in clock]
        camera = dict(position_m=[-4, 5, 2], image_size_px=[640, 480])
        hits = [dict(id='a', time_s=0., direction='incoming_to_far'),
                dict(id='b', time_s=1.4, direction='incoming_to_near')]
        points = [dict(time_s=1+dt, pixel=[200-300*dt, 150+250*dt]) for dt in np.arange(-6, 1)/60]
        shots = [dict(id=h['id'], input=dict(camera=camera, duration_s=1., detections=points))
                 for h in hits]
        events = dict(id='clip', hits=hits)
        swings = np.zeros(len(scores.times))
        swings[32] = .03
        selected = {'a': shots[0]}

        def run(rejected, path):
            video = Mock()
            video.get.side_effect = {cv2.CAP_PROP_FRAME_WIDTH: 640, cv2.CAP_PROP_FRAME_HEIGHT: 480,
                                     cv2.CAP_PROP_FRAME_COUNT: len(clock)}.__getitem__
            with patch('cv2.VideoCapture', return_value=video), \
                    patch('snufspin.swing_recovery.file_sha256', return_value='ok'), \
                    patch('snufspin.swing_recovery.measurements', return_value=path), \
                    patch('snufspin.swing_recovery._follow', side_effect=lambda v, c, obs, *args: obs):
                return recover(events, shots, scores, dict(p=swings), players, Path('clip'), 'ok',
                               rejected=rejected, selected=selected)

        outgoing = [(i+61, t, x, y) for i, t, x, y in flight()]
        self.assertEqual(run([], outgoing), (events, shots, []))
        updated, windows, audit = run([hits[1]], outgoing)
        self.assertEqual(audit[0]['unblocked_by'], ['b'])
        self.assertEqual(audit[0]['reason'], 'recovered')
        self.assertEqual(windows[0], shots[0])
        self.assertEqual(updated['hits'][-1]['time_s'], clock[62])
        self.assertEqual(len(events['hits']), 2)
        parallel = [(i, t, 400-x, y) for i, t, x, y in outgoing]
        self.assertEqual(run([hits[1]], parallel)[2][0]['reason'], 'no_reversal')
        scores.peak.return_value = (1., .1)
        self.assertEqual(run([hits[1]], outgoing)[2], [])
        swings[32] = .8
        self.assertEqual(run([], outgoing), (events, shots, []))
        self.assertEqual(run([hits[1]], outgoing)[2][0]['reason'], 'recovered')

    def test_wrong_video_rejected_before_decoding(self):
        with self.assertRaisesRegex(ValueError, 'video mismatch'):
            recover({}, [], None, {}, [], Path(__file__), 'other')


if __name__ == '__main__':
    unittest.main()
