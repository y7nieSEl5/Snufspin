from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from snufspin.contact_windows import ContactScores
from snufspin.select_shots import (Selection, Trial, _accept_join, _bridge, _confirmed_serve, _crop_choice,
                                    _possible_continuation, _serve_proposal, choose, join_continuations,
                                    launch_penalty, prepare, read_cache, read_crops, review_weak_contacts,
                                    support, variants, write_rows)
from snufspin.trajectory_selector import Peak, distinct, trajectories


CAMERA = dict(position_m=[-5, 5, 2], focal_px=[1000, 1000], principal_px=[960, 540],
              world_to_camera=[[0, 1, 0], [0, 0, -1], [1, 0, 0]], image_size_px=[1920, 1080])


def peak(i, x, y=500, strength=10, weak=False):
    return Peak(i, i/60, (x, y), strength, weak)


def fitted(bounce=None):
    return dict(method='two_arc_ode' if bounce else 'one_arc_spline', refined_bounce_s=bounce, incoming_span_s=[0., bounce or 20/60],
                samples=[dict(time_s=i/60, position_m=[5, 5 + i/10, 2.4]) for i in range(21)])


class TrajectoryTest(unittest.TestCase):
    def test_duplicate_windows_are_one_vote(self):
        strong = peak(2, 900)
        other = peak(2, 1010, strength=.4, weak=True)
        repeated = [strong, peak(2, 902, strength=9), peak(2, 899, strength=.2, weak=True)]
        self.assertEqual(distinct([other] + repeated, 1), [strong, other])

    def test_no_stationary_or_weak_only_trajectory(self):
        for frames in ([[peak(i, 990)] for i in range(20)],
                       [[peak(i, 900+6*i, strength=.49, weak=True)] for i in range(20)]):
            self.assertFalse(trajectories(frames, CAMERA, .34))

    def test_keeps_competing_tracks_and_can_use_a_weak_bridge(self):
        frames = [[peak(i, 780+6*i, strength=.41 if i == 9 else 9, weak=i == 9),
                   peak(i, 1240-6*i, strength=14)] for i in range(20)]
        paths = trajectories(frames, CAMERA, .34)
        self.assertEqual(len(paths), 2)
        self.assertEqual({tuple(p.xy[0] for p in path.points) for path in paths},
                         {tuple(780+6*i for i in range(20)), tuple(1240-6*i for i in range(20))})

    def test_does_not_splice_a_distant_smooth_run_after_gap(self):
        frames = [[peak(i, 1100-9*i)] for i in range(18)]
        frames += [[peak(i, 1610-12*(i-51))] for i in range(51, 61)]
        paths = trajectories(frames, CAMERA, 1.1)
        self.assertEqual([p.frame for p in paths[0].points], list(range(18)))

    def test_one_bounce_and_drop_a_high_score_outlier(self):
        frames = [[peak(i, 800+10*i, 620-abs(i-11)*14)] for i in range(23)]
        frames[4].append(peak(4, 1000, strength=45))
        path = trajectories(frames, CAMERA, .4)[0]
        self.assertEqual(list(path.points), [f[0] for f in frames])

    def test_holdout_precedes_decoding_and_hit_window_is_fixed(self):
        ts = [i/60 for i in range(30)]
        data = dict(timestamps_s=ts, blobs=[[[800+i*6, 500, 8]] for i in range(30)])
        detections = [dict(time_s=(i-4)/60, pixel=[800+i*6, 500]) for i in range(4, 25)]
        row = dict(id='test', input=dict(camera=CAMERA, duration_s=20/60, detections=detections))
        trial = prepare(row, dict(id='test', time_s=4/60), read_cache(data))
        self.assertEqual(trial.options['original'], detections)
        for name in ['check_original', 'check_path0']:
            for d in trial.options[name]:
                self.assertNotEqual(round(d['time_s'] * 60 + 4) % 5, 2)
        self.assertEqual([p['pixel'][0] for p in trial.options['path0']], [800+i*6 for i in range(4,25)])
        with self.assertRaises(ValueError):
            prepare(row, dict(time_s=.001), read_cache(data))

    def test_crop_branch_keeps_original_and_never_votes_for_itself(self):
        ts = [i/60 for i in range(30)]
        gap = range(10, 16)
        data = dict(video_sha256='a', timestamps_s=ts,
                    blobs=[[] if i in gap else [[800+i*6, 500, 8]] for i in range(30)])
        crops = dict(video_sha256='a', timestamps_s=ts,
                     pixels=[[[800+i*6, 500]] if i in gap else [] for i in range(30)])
        row = dict(id='test', input=dict(camera=CAMERA, duration_s=.5, detections=[]))
        cache = read_cache(data)
        baseline = prepare(row, dict(time_s=0), cache)
        trial = prepare(row, dict(time_s=0), cache, read_crops(data, crops))
        self.assertEqual(trial.withheld, baseline.withheld)
        self.assertEqual(trial.withheld[2], [])
        self.assertEqual(trial.options['path0'], baseline.options['path0'])
        self.assertEqual(trial.crop_times, ts[10:16])
        for d in trial.options['check_crop']:
            self.assertNotEqual(round(d['time_s'] * 60) % 5, 2)
        for bad in [dict(video_sha256='b'), dict(timestamps_s=ts[1:]), dict(pixels=[])]:
            with self.assertRaises(ValueError):
                read_crops(data, dict(crops, **bad))

    def test_recovered_bounce_requires_repeatability_and_strong_votes(self):
        fits = dict(original=fitted(), crop=fitted(.25), check_crop=fitted(.24))
        for sample in fits['crop']['samples']:
            sample['position_m'][0] += sample['time_s']*20

        def accepts(count):
            return _crop_choice(fits, dict(original=3, crop=count), 'far', 'original', {})

        self.assertTrue(accepts(4))
        self.assertFalse(accepts(3))
        fits['check_crop'] = fitted(.15)
        self.assertFalse(accepts(6))
        fits['check_crop'] = fitted(.25)
        fits['original'] = fitted(.2)
        self.assertFalse(accepts(6))

    def test_no_extrapolation_or_double_counting_for_support(self):
        frames = [[peak(i, 960+i*10), peak(i, 961+i*10)] for i in [2, 7, 12, 17, 22]]
        self.assertEqual(support(fitted(), CAMERA, frames), 4)
        self.assertEqual(support({}, CAMERA, frames), 0)

    def test_launch_rejects_parallel_court_rolling_and_reversed_paths(self):
        fit = fitted()
        for i, sample in enumerate(fit['samples']):
            sample['position_m'][0] += i
        self.assertEqual(launch_penalty(fit, 'far'), 0)
        self.assertEqual(launch_penalty(fit, 'near'), float('inf'))
        for sample in fit['samples']:
            sample['position_m'][1] += 15
        self.assertEqual(launch_penalty(fit, 'far'), float('inf'))
        for sample in fit['samples']:
            sample['position_m'][1:] = [5, .05]
        self.assertEqual(launch_penalty(fit, 'far'), float('inf'))

    def test_late_fragment_cannot_win_on_votes_alone(self):
        flight = fitted()
        for i, point in enumerate(flight['samples']):
            point['position_m'][0] += i * .5
        self.assertEqual(launch_penalty(flight, None), 0)
        flight['samples'] = flight['samples'][12:]
        self.assertEqual(launch_penalty(flight, None), float('inf'))

    def test_abstain_in_tie_and_protect_existing_bounce(self):
        trial = Trial(dict(input=dict(camera=CAMERA)), dict(original=[], path0=[], path1=[]),
                      [[peak(i, 960+i*10)] for i in [2, 7, 12, 17]], [12., 11.])
        flight = fitted()
        for i, sample in enumerate(flight['samples']):
            sample['position_m'][0] += i
        fits = dict(original=dict(method='unresolved'), path0=flight, path1=flight,
                    check_path0=fitted(), check_path1=fitted())
        self.assertIsNone(choose(trial, fits)[0])
        del fits['check_path0']
        self.assertEqual(choose(trial, fits)[0], 'path1')
        fits['original'] = fitted(.25)
        self.assertEqual(choose(trial, fits)[0], 'original')


class ServeTimingTest(unittest.TestCase):
    def setUp(self):
        self.clock = np.arange(100)/60
        self.hit = dict(direction='incoming_to_far', time_s=0.)
        self.flight = dict(fitted(.9), landing_m=[16, 5, .033], stroke='serve',
                           samples=[dict(time_s=.4, position_m=[1, 5, 2.6]),
                                    dict(time_s=.9, position_m=[16, 5, .033])])
        self.fits = dict(original=fitted(), path0=self.flight, check_path0=dict(self.flight))
        self.decision = dict(reason='incompatible_launch', choice='original',
                             held_out_matches=dict(original=3, path0=6),
                             evidence=dict(path0=dict(crossing=True, competing=None)))

    def propose(self):
        return _serve_proposal(self.hit, self.decision, self.fits, self.clock)

    def test_requires_a_repeatable_service_landing_and_clear_margin(self):
        self.assertEqual(self.propose()['time_s'], self.clock[23])
        self.flight['samples'][0]['time_s'] = .7
        self.assertIsNone(self.propose())
        self.flight['samples'][0]['time_s'] = .4
        self.fits['check_path0']['refined_bounce_s'] = .8
        self.assertIsNone(self.propose())
        self.fits['check_path0']['refined_bounce_s'] = .9
        self.decision['held_out_matches']['original'] = 5
        self.assertIsNone(self.propose())
        self.decision['held_out_matches']['original'] = 3
        self.fits['original']['refined_bounce_s'] = .6
        self.assertIsNone(self.propose())
        self.fits['original'] = fitted()
        self.flight['landing_m'][0] = 21
        self.assertIsNone(self.propose())

    def test_refit_must_confirm_arm_bounce_and_votes(self):
        proposal = self.propose()
        t = proposal['time_s']
        fit = dict(self.flight, samples=[dict(s, time_s=s['time_s']-t) for s in self.flight['samples']],
                   refined_bounce_s=.9-t, incoming_span_s=[.4-t, .9-t])
        row = Selection(dict(self.hit, time_s=t), dict(input=dict(camera=CAMERA, detections=[])), fit,
                        dict(choice='original', reject_hit=False, held_out_matches=dict(original=6)), [])
        self.assertFalse(_confirmed_serve(row, proposal, None))
        with patch('snufspin.select_shots.classify', return_value=dict(family='serve', pose=dict(overhead=True))):
            self.assertTrue(_confirmed_serve(row, proposal, None))
            row.decision['held_out_matches']['original'] = 5
            self.assertFalse(_confirmed_serve(row, proposal, None))
            row.decision['held_out_matches']['original'] = 6
            fit['refined_bounce_s'] += .06
            self.assertFalse(_confirmed_serve(row, proposal, None))


class ContinuationTest(unittest.TestCase):
    def setUp(self):
        self.cut = 20/60
        ts = np.arange(40)/60
        frames = dict(id='a', classes=['hit'], frame_times_s=ts, probabilities=[[0.]]*40)
        signals = dict(id='a', video_sha256='v', times_s=ts, motion=np.zeros((40, 2, 2)), frames=frames)
        self.scores = ContactScores(signals, 'v', ts, 'a')
        blobs = [[[800+i*6, 500, 8]] for i in range(40)]
        self.cache = read_cache(dict(timestamps_s=ts.tolist(), blobs=blobs))
        self.points = [dict(time_s=i/60, pixel=b[0][:2]) for i, b in enumerate(blobs)]
        self.rows = []
        for n in (0, 20):
            hit = dict(id=str(n), time_s=n/60, direction='incoming_to_far')
            pts = [dict(self.points[n+i], time_s=i/60) for i in range(20)]
            shot = dict(id=str(n), input=dict(camera=CAMERA, duration_s=19/60, detections=pts))
            decision = dict(reject_hit=False, choice='original', held_out_matches=dict(original=4),
                            evidence=dict(original=dict(incompatible_launch=False)),
                            contact_activity=dict(near=.4, far=1.6))
            self.rows.append(Selection(hit, shot, dict(fitted(), id=str(n)), decision, []))

    def test_weak_review_needs_measurements_and_preserves_native_contacts(self):
        r = self.rows[1]
        r.decision.update(choice=None, reason='no_motion_support')
        r.physics = dict(method='unresolved', refined_bounce_s=None)

        def review():
            review_weak_contacts([r], self.scores)
            self.assertFalse(r.decision['reject_hit'])
            return r.physics.pop('contact_review', {}).get('reason')

        self.assertIsNone(review())
        self.scores.motion[20] = [.12, .9]
        self.assertEqual(review(), 'weak_unresolved_contact')
        r.hit['source'] = 'native_swing'
        self.assertIsNone(review())
        del r.hit['source']
        r.decision['contact_activity']['near'] = None
        self.assertIsNone(review())
        r.decision['contact_activity']['near'] = 1.5
        self.scores.motion[21, 0] = .30
        self.assertIsNone(review())
        self.scores.motion[21, 0] = .2
        r.decision.update(choice='original', reason='no_supported_path',
                          evidence=dict(original=dict(crossing=True, competing=None),
                                        path0=dict(competing='outside_court')))
        self.assertIsNone(review())
        r.decision['evidence']['original']['crossing'] = False
        self.assertEqual(review(), 'weak_disputed_flight')
        r.physics['refined_bounce_s'] = .2
        self.assertIsNone(review())

    def test_requires_observed_inactivity_and_protects_real_returns(self):
        a, b = self.rows

        def eligible():
            return _possible_continuation(a, b, self.scores)

        self.assertTrue(eligible())
        b.decision['contact_activity']['near'] = None
        self.assertFalse(eligible())
        b.decision['contact_activity']['near'] = 1.09
        self.assertFalse(eligible())
        b.decision['contact_activity']['near'] = .3
        self.scores.motion[22, 0] = .6
        self.assertFalse(eligible())
        self.scores.motion[:] = 0
        a.hit['direction'] = 'incoming_to_near'
        self.assertFalse(eligible())
        b.decision['evidence']['original']['incompatible_launch'] = True
        self.assertTrue(eligible())
        a.hit['source'] = 'native_swing'
        self.assertFalse(eligible())

    def test_requires_matching_tracks_and_withheld_support_on_both_sides(self):
        row = dict(id='0', input=dict(camera=CAMERA, duration_s=39/60, detections=self.points))
        trial = prepare(row, self.rows[0].hit, self.cache)
        left, right = [r.shot['input']['detections'] for r in self.rows]
        self.assertTrue(_bridge(trial, self.cut, left, right))
        other = [dict(d, pixel=[1500, 300]) for d in right]
        self.assertIsNone(_bridge(trial, self.cut, left, other))
        trial.withheld = trial.withheld[:4]
        self.assertIsNone(_bridge(trial, self.cut, left, right))

    def test_cannot_drop_or_move_a_landing_or_lose_support(self):
        a, b = self.rows
        joined = Selection(a.hit, a.shot, fitted(), dict(a.decision), [])
        b.physics['refined_bounce_s'] = .2
        self.assertFalse(_accept_join(a, b, joined, self.cut))
        joined.physics['refined_bounce_s'] = .2
        self.assertFalse(_accept_join(a, b, joined, self.cut))
        joined.physics['refined_bounce_s'] += self.cut
        self.assertTrue(_accept_join(a, b, joined, self.cut))
        joined.decision['held_out_matches'] = dict(original=3)
        self.assertFalse(_accept_join(a, b, joined, self.cut))

    def test_join_keeps_the_clock_and_both_bounces_without_a_second_launch(self):
        def infer_fixture(trials, directory, *_):
            samples = []
            for i in range(40):
                x = 2 + i*.4
                xyz = [x, 5 + (x+5)*(-160+6*i)/1000, 2 + (x+5)*.04]
                samples.append(dict(time_s=i/60, position_m=xyz))
            write_rows(directory/'fits.jsonl', [dict(fitted(.24), id=v['id'], samples=samples)
                                                for v in variants(trials)])

        for row in self.rows:
            row.physics.update(refined_bounce_s=.24, landing_m=[11, 5, .033])
        raw = [r.shot for r in self.rows]
        with TemporaryDirectory() as tmp, patch('snufspin.select_shots.infer', infer_fixture):
            join_continuations(self.rows, raw, self.scores, self.cache, None, Path(tmp), None, None)
        a, b = self.rows
        self.assertTrue(b.decision['reject_hit'])
        self.assertEqual(b.physics['method'], 'unresolved')
        self.assertEqual(b.shot['input']['detections'], [])
        self.assertEqual(a.physics['refined_bounce_s'], .24)
        self.assertAlmostEqual(a.physics['additional_bounces'][0]['time_s'], self.cut+.24)
        self.assertEqual(raw[1]['input']['detections'][0]['time_s'], 0.)
        np.testing.assert_allclose([d['time_s'] for d in a.shot['input']['detections']], self.scores.times)


if __name__ == '__main__':
    unittest.main()
