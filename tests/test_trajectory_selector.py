import unittest

from snufspin.select_shots import (Trial, _crop_choice, choose, launch_penalty, prepare,
                                    read_cache, read_crops, support)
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


if __name__ == '__main__':
    unittest.main()
