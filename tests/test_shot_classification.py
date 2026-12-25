from math import pi
import unittest

from snufspin.shot_classification import annotate, classify, contact_player, display_label, incoming, stroke_side


HIT = dict(id='b', time_s=1., direction='incoming_to_far')
LAST = dict(id='a', time_s=0., direction='incoming_to_near')
RIGHT = {'near': 'right', 'far': 'right'}
INPUT = dict(camera=dict(world_to_camera=[[0, -1, 0]]), duration_s=1., detections=[])


def poses(offset, hand=10, height=50, x_m=0, side='near'):
    window = []
    for i in range(-6, 5):
        joints = [[100, 50, .95] for _ in range(17)]
        joints[9] = joints[10] = [0, 0, 0]
        joints[hand] = [100 + offset, height, .95]
        player = dict(visible=True, track_id='one', x_m=x_m, keypoints=joints,
                      box_xyxy_px=[80, 0, 120, 100])
        window.append((i/30, {side: [player]}))
    return window


def flight():
    samples = [dict(time_s=i/10, position_m=[22-2*i, 4, 1.1]) for i in range(11)]
    return dict(reason='no_bounce_detected', samples=samples, refined_bounce_s=None)


class ClassificationTest(unittest.TestCase):
    def test_replay_contact_and_ball_outvote_sweep(self):
        self.assertEqual(stroke_side(dict(prep=-.209, contact=.177, finish=.291, ball=.605)), 'forehand')
        self.assertEqual(stroke_side(dict(finish=.08, ball=-.456)), 'backhand')
        self.assertIsNone(stroke_side(dict(ball=.01)))

    def test_opening_serve_without_ankles_or_with_depth_drift(self):
        fit = dict(method='two_arc_ode', stroke='serve',
                   samples=[dict(time_s=.02, position_m=[25, 4, 2.9])])
        for w in [[], poses(0, height=25, side='far', x_m=27.4)]:
            self.assertEqual(classify(LAST, INPUT, fit, w)['family'], 'serve')
        mid = dict(LAST, time_s=2)
        self.assertEqual(classify(mid, INPUT, fit, w, (HIT, 1., flight()))['family'], 'overhead')

    def test_two_sided_contact_overrules_late_doubles_outlier(self):
        w = poses(12)
        for _, frame in w:
            frame['near'].append(dict(frame['near'][0], track_id='two', box_xyxy_px=[300,0,340,100]))
        points = [dict(time_s=t, pixel=[110,50]) for t in [-.1,-.07,-.03]]
        points.append(dict(time_s=.1, pixel=[320,50]))
        self.assertEqual(contact_player(w, points), ('near', 'one'))
        self.assertIsNone(contact_player(w, points[-1:]))

    def test_volley_with_short_tracking_gap(self):
        f = flight()
        f['samples'] = f['samples'][:-2]
        self.assertEqual(incoming((LAST, 1., f), HIT, {}), 'airborne')
        f['samples'].pop()
        shot = classify(HIT, INPUT, dict(stroke='volley'), poses(10,x_m=6), (LAST, 1., f))
        self.assertEqual(shot['family'], 'volley')
        f['refined_bounce_s'] = .5
        self.assertEqual(classify(HIT, INPUT, dict(stroke='volley'), poses(10,x_m=6),
                                  (LAST, 1., f))['family'], 'groundstroke')

    def test_bystander_and_unsupported_single_arc(self):
        inputs = dict(INPUT, detections=[dict(time_s=.02, pixel=[360,45])])
        self.assertEqual(classify(HIT, inputs, {}, poses(10))['pose'], {})
        event = dict(HIT, persistent=True)
        fit = dict(method='one_arc_spline', samples=[dict(time_s=.01,position_m=[11,4,1])])
        annotate([event], {'b': dict(input=INPUT)}, {'b': fit}, {'b': poses(10,x_m=1)})
        self.assertEqual(event['review_reason'], 'incompatible_spline_launch')
        self.assertNotIn('review_only', fit['classification'])

    def test_net_serve_keeps_label_when_curve_crosses_stop(self):
        event = dict(LAST, persistent=True, net_terminated=True)
        fit = dict(method='one_arc_spline', reason='no_bounce_detected', stroke='serve',
                   samples=[dict(time_s=.01, position_m=[23,3,2.8]),
                            dict(time_s=.5, position_m=[10,4,.7])])
        annotate([event], {'a': dict(input=INPUT)}, {'a': fit}, {'a': []})
        self.assertEqual(fit['classification']['family'], 'serve')
        self.assertEqual(event['review_reason'], 'crossed_net_stop')

    def test_single_wrist_and_reversed_camera(self):
        # A stationary visible wrist alone cannot establish racket ownership.
        self.assertIsNone(classify(HIT, INPUT, {}, poses(-20))['wing'])
        self.assertEqual(classify(HIT, INPUT, {}, poses(-20), hands=RIGHT)['wing'], 'backhand')
        self.assertEqual(classify(HIT, INPUT, {}, poses(20), hands=RIGHT)['wing'], 'forehand')
        reverse = dict(INPUT, camera=dict(world_to_camera=[[0, 1, 0]]))
        self.assertEqual(classify(HIT, reverse, {}, poses(20), hands=RIGHT)['wing'], 'backhand')
        self.assertEqual(classify(LAST, INPUT, {}, poses(20, side='far'), hands=RIGHT)['wing'], 'backhand')
        left = classify(HIT, INPUT, {}, poses(20, hand=9), hands={'near': 'left'})
        self.assertEqual(left['wing'], 'backhand')
        self.assertIsNone(classify(HIT, INPUT, {}, poses(20, hand=9))['wing'])

    def test_follow_through_and_oblique_view(self):
        sequence = poses(-20)[:4] + poses(15)[4:]
        self.assertEqual(classify(HIT, INPUT, {}, sequence)['wing'], 'backhand')
        inputs = dict(INPUT, camera=dict(world_to_camera=[[1, 0, 0]]))
        self.assertIsNone(classify(HIT, inputs, {}, sequence)['wing'])

    def test_ball_breaks_tie_only_with_pose_support(self):
        inputs = dict(INPUT, detections=[dict(time_s=.05, pixel=[62, 45])])
        self.assertEqual(classify(HIT, inputs, {}, poses(2), hands=RIGHT)['wing'], 'backhand')
        self.assertIsNone(classify(HIT, inputs, {}, [])['wing'])
        tracks = poses(2)
        for _, frame in tracks:
            frame['near'].append(dict(frame['near'][0], track_id='two'))
        self.assertIsNone(classify(HIT, inputs, {}, tracks, hands=RIGHT)['wing'])
        for _, frame in tracks:
            frame['near'][1]['box_xyxy_px'] = [300, 0, 340, 100]
        self.assertEqual(classify(HIT, inputs, {}, tracks, hands=RIGHT)['pose']['track_id'], 'one')

    def test_incoming_only_and_preserve_original(self):
        fits = dict(a=flight(), b=dict(stroke='groundstroke', refined_bounce_s=.5))
        shots = {k: dict(input=INPUT) for k in fits}
        annotate([LAST, HIT], shots, fits, dict(a=[], b=poses(-20)), hands=RIGHT)
        self.assertEqual(display_label(fits['b']['classification']), 'backhand volley')
        self.assertEqual(fits['b']['stroke'], 'groundstroke')
        fits['a']['refined_bounce_s'] = .85
        annotate([LAST, HIT], shots, fits, dict(a=[], b=poses(-20)), hands=RIGHT)
        self.assertEqual(fits['b']['classification']['family'], 'groundstroke')

    def test_no_bounce_is_insufficient(self):
        for fit in [{}, dict(flight(), detected_bounce=dict(time_s=.5)),
                    dict(flight(), samples=flight()['samples'][::2]),
                    dict(flight(), refined_bounce_s=.99)]:
            self.assertEqual(incoming((LAST, 1., fit), HIT, {}), 'unknown')
        self.assertEqual(incoming((LAST, .6, flight()), HIT, {}), 'unknown')
        self.assertEqual(incoming((LAST, 1., flight()), HIT, dict(x_m=8)), 'unknown')
        self.assertEqual(incoming((dict(HIT, time_s=0), 1., flight()), HIT, {}), 'unknown')
        self.assertIsNone(classify(HIT, INPUT, dict(stroke='volley'), [])['family'])

    def test_spin_guards(self):
        def style(**spin):
            return classify(HIT, INPUT, dict(stroke='groundstroke', spin=spin), [])['style']
        for rpm, expected in [(-301, 'slice'), (-300, 'flat'), (300, 'flat'), (301, 'topspin')]:
            self.assertEqual(style(status='rpm_and_class', rpm=rpm), expected)
        self.assertIsNone(style(status='abstain', rpm=800))
        self.assertEqual(style(**{'status': 'class_only', 'class': 'slice'}), 'slice')

    def test_serve_and_overhead(self):
        fit = dict(stroke='serve', samples=[dict(time_s=.05, position_m=[1, 4, 2.5])])
        for top, side, expected in [(100, 200, 'flat'), (1100, 550, 'kick'),
                                    (200, -1200, 'slice'), (900, 900, None), (-1200, 0, None)]:
            fit.update(spin=dict(status='rpm_and_class', rpm=top),
                       neural_spin_rad_s=[0, side*pi/30])
            result = classify(HIT, INPUT, fit, poses(0, height=25))
            self.assertEqual(result['family'], 'serve')
            self.assertIsNone(result['wing'])
            self.assertEqual(result['style'], expected)
        fit.pop('neural_spin_rad_s')
        self.assertIsNone(classify(HIT, INPUT, fit, poses(0, height=25))['style'])
        self.assertEqual(classify(HIT, INPUT, fit, poses(0, height=25, x_m=8))['family'], 'overhead')
        self.assertEqual(classify(HIT, INPUT, fit, poses(0, height=25),
                                  (LAST, 1., flight()))['family'], 'overhead')
        self.assertIsNone(classify(HIT, INPUT, fit, poses(15))['family'])
        fit.update(landing_m=[16, 5, .033], refined_bounce_s=.5)
        self.assertEqual(classify(HIT, INPUT, fit, poses(15))['family'], 'serve')
        fit['landing_m'][0] = 20
        self.assertIsNone(classify(HIT, INPUT, fit, poses(15))['family'])

    def test_high_backhand_at_net_with_wrist_near_shoulder(self):
        inputs = dict(INPUT, detections=[dict(time_s=.01, pixel=[65, -12])])
        fit = dict(stroke='serve', samples=[dict(time_s=.01, position_m=[7, 4, 2.09])])
        result = classify(HIT, inputs, fit, poses(-22, height=44, x_m=8), hands=RIGHT)
        self.assertEqual(display_label(result), 'backhand overhead')
        low = dict(INPUT, detections=[dict(time_s=.01, pixel=[65, 45])])
        self.assertEqual(display_label(classify(HIT, low, fit, poses(-22, height=44, x_m=8), hands=RIGHT)),
                         'backhand')

    def test_review_flag_survives_classification_but_preserves_volleys_and_serves(self):
        fits = dict(a=flight(), b=dict(method='unresolved', contact_review=dict(reason='weak_unresolved_contact')))
        shots = {k: dict(input=INPUT) for k in fits}
        windows = dict(a=[], b=poses(-20))
        annotate([HIT], shots, fits, windows)
        self.assertEqual(fits['b']['classification']['review_only'], 'weak_unresolved_contact')
        annotate([LAST, HIT], shots, fits, windows)
        self.assertNotIn('review_only', fits['b']['classification'])
        fits['b'].update(stroke='serve', samples=[dict(time_s=.05, position_m=[1, 4, 2.5])])
        annotate([HIT], shots, fits, dict(b=poses(0, height=25)))
        self.assertNotIn('review_only', fits['b']['classification'])

    def test_quiet_wrist_requires_conflicting_evidence(self):
        fits = dict(a=flight(), b=dict(method='unresolved', reason='no_player_support'))
        shots = {k: dict(input=INPUT) for k in fits}
        windows = dict(a=[], b=poses(-20))
        annotate([LAST, HIT], shots, fits, windows)
        self.assertNotIn('review_only', fits['b']['classification'])
        annotate([HIT], shots, fits, windows)
        self.assertEqual(fits['b']['classification']['review_only'], 'quiet_unresolved_contact')
        fits['b'] = dict(samples=[dict(time_s=.02, position_m=[1, 4, 1])])
        annotate([HIT], shots, fits, windows)
        self.assertNotIn('review_only', fits['b']['classification'])
        fits['b']['samples'][0]['position_m'][0] = 19
        annotate([HIT], shots, fits, windows)
        self.assertEqual(fits['b']['classification']['review_only'], 'quiet_incompatible_launch')

    def test_continuation_after_bounce_is_retained_for_review(self):
        first = dict(HIT, id='a', time_s=0.)
        fits = dict(a=dict(refined_bounce_s=.6), b=flight())
        shots = {k: dict(input=INPUT) for k in fits}
        annotate([first, HIT], shots, fits, dict(a=[], b=[]))
        self.assertEqual(fits['b']['classification']['review_only'], 'continuing_after_bounce')
        self.assertEqual(fits['b']['samples'], flight()['samples'])


def swing(hand, rise=0, track='one'):
    frames = poses(0, hand=hand)
    for t, frame in frames:
        p = frame['near'][0]
        p['track_id'] = track
        p['keypoints'][hand] = [100 + (1 if hand == 10 else -1)*(20 - 110*t), 60-rise*t, .95]
        p['keypoints'][19-hand] = [100, 60, .95]
    return frames


class StrokePoseTest(unittest.TestCase):
    def test_auto_hand_and_track_specific_override(self):
        for wrist, hand in [(9, 'left'), (10, 'right')]:
            result = classify(HIT, INPUT, {}, swing(wrist))
            self.assertEqual(result['pose']['hand'], hand)
            self.assertEqual(result['wing'], 'forehand')
        explicit = classify(HIT, INPUT, {}, swing(9), hands={'near': 'right', ('near', 'one'): 'left'})
        self.assertEqual(explicit['pose']['hand'], 'left')
        self.assertEqual(explicit['pose']['hand_source'], 'override')

    def test_mixed_doubles_and_quiet_contacts(self):
        windows = [swing(9, track='a'), swing(10, track='b')] * 2
        for wrist, track in [(9, 'a'), (10, 'b'), (9, 'c')]:
            quiet = poses(20, hand=wrist)
            for _, frame in quiet:
                frame['near'][0]['track_id'] = track
            windows.append(quiet)
        hits = [dict(HIT, id=i, time_s=2*i) for i in range(len(windows))]
        fits = {i: {} for i in range(len(hits))}
        annotate(hits, {i: dict(input=INPUT) for i in fits}, fits, dict(enumerate(windows)))
        self.assertEqual([fits[i]['classification']['wing'] for i in (4, 5, 6)],
                         ['backhand', 'forehand', None])
        self.assertEqual(fits[4]['classification']['pose']['hand_source'], 'track')

    def test_calibrated_oblique_and_ambiguous_depth(self):
        camera = dict(world_to_camera=[[.6, -.8, 0], [0, 0, -1], [.8, .6, 0]],
                      position_m=[-8, -6, 1], principal_px=[100, 50], focal_px=[600, 600])
        for x, expected in [(65, 'backhand'), (150, 'forehand'), (103, None)]:
            inputs = dict(INPUT, camera=camera, detections=[dict(time_s=.005, pixel=[x, 50])])
            result = classify(HIT, inputs, {}, poses(1), hands=RIGHT)
            self.assertEqual(result['wing'], expected)
        # The same ray at a much later timestamp can lie on either side.
        inputs['detections'] = [dict(time_s=.11, pixel=[150, 50])]
        self.assertIsNone(classify(HIT, inputs, {}, poses(1), hands=RIGHT)['wing'])

    def test_paired_grip_supports_backhand_without_relabeling_forehands(self):
        for sign, expected in [(-1, 'backhand'), (1, 'forehand')]:
            frames = poses(0)
            for t, frame in frames:
                joints = frame['near'][0]['keypoints']
                joints[10] = [100 + sign*(6 - 60*t), 60, .95]
                joints[9] = [100 + sign*(15 - 60*t), 60, .95]
            result = classify(HIT, INPUT, {}, frames, hands=RIGHT)
            self.assertTrue(result['pose']['paired'])
            self.assertEqual(result['wing'], expected)
        self.assertFalse(classify(HIT, INPUT, {}, swing(10))['pose']['paired'])

    def test_vertical_path_is_a_style_estimate_only(self):
        for rise, expected in [(140, 'topspin'), (-140, 'slice'), (0, None)]:
            fit = dict(stroke='groundstroke', spin=dict(status='abstain', rpm=None))
            result = classify(HIT, INPUT, fit, swing(9, rise))
            self.assertEqual(result['style'], expected)
            self.assertEqual(result['style_source'], 'pose' if expected else None)
            self.assertIsNone(fit['spin']['rpm'])
            fit['spin'] = dict(status='rpm_and_class', rpm=0)
            result = classify(HIT, INPUT, fit, swing(9, rise))
            self.assertEqual((result['style'], result['style_source']), ('flat', 'flight'))
            fit['spin'] = {'status': 'class_only', 'class': 'slice'}
            self.assertEqual(classify(HIT, INPUT, fit, swing(9, rise))['style'], 'slice')
        fit = dict(stroke='groundstroke')
        self.assertIsNone(classify(HIT, INPUT, fit, swing(9, 140), (LAST, 1., flight()))['style'])
        self.assertIsNone(classify(HIT, INPUT, fit, swing(9, 140)[:7])['style'])

    def test_shared_path_without_a_hand_vote_and_motion_guards(self):
        frames = swing(9, 140)
        for _, frame in frames:
            joints = frame['near'][0]['keypoints']
            x, y, _ = joints[9]
            joints[10] = [x+6, y, .95]
        fit = dict(stroke='groundstroke', spin={'status': 'abstain'})
        estimated = classify(HIT, INPUT, fit, frames)
        self.assertTrue(estimated['pose']['paired'])
        self.assertIsNone(estimated['pose']['hand'])
        self.assertEqual(estimated['style'], 'topspin')
        for guarded in [dict(fit, method='unresolved'), dict(fit, spin={'reason': 'at_ode_bound'})]:
            self.assertIsNone(classify(HIT, INPUT, guarded, frames)['style'])
        self.assertIsNone(classify(dict(HIT, net_terminated=True), INPUT, fit, frames)['style'])
        for t, frame in frames:
            joints = frame['near'][0]['keypoints']
            for j in (5, 6, 11, 12):
                joints[j][1] -= 140*t
        self.assertIsNone(classify(HIT, INPUT, fit, frames, hands=RIGHT)['style'])
