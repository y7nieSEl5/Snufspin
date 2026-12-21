import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from snufspin.flight_evidence import contact_activity, evidence, explanation, rejection_reason
from snufspin.select_shots import Trial, select, write_rows


def player(side, t, swing=0):
    # Walk across the frame while independently moving one wrist.
    points = [[100 + 40*t, 60, .9] for _ in range(17)]
    points[9][0] += swing * 100*t
    return dict(track_id=side, visible=True, keypoints=points, y_m=7 - t,
                box_xyxy_px=[70, 10, 130, 110])


def poses(swing=0):
    return [(i/30, dict(near=[player('near', i/30, swing)], far=[player('far', i/30)]))
            for i in range(-7, 31)]


def flight(y=5, z=1):
    return dict(method='one_arc_spline', incoming_span_s=[0, 1], refined_bounce_s=None,
                speed_kmh=70, samples=[dict(time_s=i/30, position_m=[i/2, y, z])
                                       for i in range(31)])


class FlightEvidenceTest(unittest.TestCase):
    def test_walking_is_not_a_swing_and_receiver_can_close(self):
        tracks = poses(2.)
        m = evidence(flight(), [], 6, tracks)
        self.assertAlmostEqual(m['swing'], 2.)
        self.assertAlmostEqual(m['preparation'], 0.)
        self.assertGreater(m['closing_m'], .7)
        self.assertEqual(m['hitter'], 'near')
        # A reversed reconstruction must not override a known hitter side.
        self.assertEqual(evidence(flight(), [], 6, tracks, 'near')['hitter'], 'far')
        self.assertIsNone(explanation(m, False, False, 1.))

    def test_missing_wrists_and_short_clips_do_not_veto_hits(self):
        tracks = poses()
        both = contact_activity(tracks)
        self.assertIsNone(rejection_reason({}, both, .21))
        self.assertEqual(rejection_reason({}, both, 1.), 'inactive_players')
        for _, frame in tracks:
            for j in (9, 10):
                frame['near'][0]['keypoints'][j][2] = 0
        self.assertIsNone(rejection_reason({}, contact_activity(tracks), 1.))
        self.assertIsNone(rejection_reason({}, contact_activity([]), 1.))
        self.assertIsNone(rejection_reason({'other': dict(competing=None)}, both, 1.))

    def test_predictable_distractors_and_clipped_flights(self):
        for fit, expected in [(flight(y=16), 'outside_court'), (flight(z=.1), 'ground_motion')]:
            m = evidence(fit, [], 12, [])
            self.assertEqual(explanation(m, False, False, 1.), expected)
        m = evidence(flight(), [], 0, [])
        m.update(progress_m=.3, crossing=False)
        self.assertEqual(explanation(m, True, False, 1.), 'unsupported_fragment')
        self.assertIsNone(explanation(m, True, False, .2))
        self.assertIsNone(explanation(m, True, True, 1.))

    def test_receiver_movement_can_protect_a_dubious_launch(self):
        tracks = poses()
        m = evidence(flight(), [], 4, tracks)
        self.assertIsNone(explanation(m, True, False, 1.))
        m['closing_m'] = 0.
        self.assertEqual(explanation(m, True, False, 1.), 'no_player_support')
        self.assertIsNone(explanation(m, False, False, 1.))
        m['preparation'] = None
        self.assertIsNone(explanation(m, True, False, 1.))

    def test_wrist_attachment_needs_sustained_overlap_away_from_hit(self):
        tracks = poses()
        points = [dict(time_s=t, pixel=[100+40*t, 60]) for t, _ in tracks if t >= 0]
        fit = flight()
        fit['samples'] = fit['samples'][:18]
        self.assertEqual(explanation(evidence(fit, points[:18], 3, tracks),
                                     False, False, 1.), 'limb_motion')
        self.assertEqual(evidence(fit, points[:5], 3, tracks)['attached'], 0.)
        self.assertIsNone(explanation(evidence(flight(), points, 3, tracks), False, False, 1.))

    def test_rejected_metrics_are_cleared_and_strong_contact_keeps_id(self):
        trials = [Trial(dict(id=key, input=dict(duration_s=1., camera={})),
                        dict(original=[]), [], [], poses=tracks)
                  for key, tracks in [('quiet', poses()), ('strong', poses(2.)), ('unknown', [])]]
        events = dict(id='clip', hits=[dict(time_s=i) for i in range(3)])
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_rows(out / 'fits.jsonl', [dict(flight(y=20), id=f'{i}_original') for i in range(3)])
            select(trials, out, events)
            retained = json.loads((out / 'events.jsonl').read_text())
            self.assertEqual([h['id'] for h in retained['hits']], ['strong', 'unknown'])
            self.assertEqual(len(events['hits']), 3)
            for line in (out / 'physics.jsonl').read_text().splitlines():
                fit = json.loads(line)
                self.assertEqual(fit['samples'], [])
                self.assertEqual(fit['method'], 'unresolved')
                self.assertIsNone(fit['speed_kmh'])
                self.assertEqual(fit['spin']['status'], 'abstain')


class SelectorReviewTest(unittest.TestCase):
    def test_replay_excludes_the_review_only_hit_and_its_bounce(self):
        from benchmarks.recovery.score_selector import score
        events = dict(id='clip', hits=[dict(id='a', time_s=1.), dict(id='b', time_s=2.)])
        results = [dict(id=k, method='two_arc_ode', refined_bounce_s=.5) for k in 'ab']
        results[0]['classification'] = dict(review_only='weak_disputed_flight')
        review = dict(key='clip', sha256='hash', downtime=[[0, 1.5]], marks=[dict(kind='hit', time=2.)])
        self.assertEqual(score(events, results, review)['hit_predictions'], 2)
        visible = score(events, results, review, replay=True)
        self.assertEqual(visible['hit_predictions'], 1)
        self.assertEqual(visible['hit_matches'], 1)
        self.assertEqual(visible['bounce_predictions'], 1)
        self.assertEqual(visible['downtime_calls'], 0)

    def test_second_bounce_is_scored_on_the_surviving_hit_clock(self):
        from benchmarks.recovery.score_selector import score
        events = dict(id='clip', hits=[dict(id='first', time_s=2.)])
        results = [dict(id='first', method='two_arc_ode', refined_bounce_s=.5,
                        additional_bounces=[dict(time_s=1.4, source='second')]),
                   dict(id='second', method='unresolved', refined_bounce_s=None)]
        review = dict(key='clip', sha256='hash', downtime=[],
                      marks=[dict(kind='bounce', time=t) for t in (2.5, 3.4)])
        scores = score(events, results, review)
        self.assertEqual(scores['hit_predictions'], 1)
        self.assertEqual(scores['bounce_predictions'], 2)
        self.assertEqual(scores['bounce_matches'], 2)

    def test_repeated_predictions_and_rejected_rows_do_not_add_matches(self):
        from benchmarks.recovery.score_selector import score
        events = dict(id='clip', hits=[dict(id='a', time_s=1.), dict(id='b', time_s=1.05)])
        results = [dict(id=k, method='two_arc_ode', refined_bounce_s=.6) for k in 'abc']
        review = dict(key='clip', sha256='hash', downtime=[[.5, 1.5]],
                      marks=[dict(kind='hit', time=1.04), dict(kind='bounce', time=1.62)])
        scores = score(events, results, review)
        self.assertEqual(scores['hit_matches'], 1)
        self.assertEqual(scores['bounce_matches'], 1)
        self.assertEqual(scores['deep_downtime_fits'], 1)
        self.assertEqual(scores['bounce_predictions'], 2)
        with self.assertRaises(ValueError):
            score(dict(events, video_sha256='other'), results, review)
