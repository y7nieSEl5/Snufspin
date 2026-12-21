from math import pi
import unittest

from snufspin.shot_classification import annotate, classify, display_label, incoming


HIT = dict(id='b', time_s=1., direction='incoming_to_far')
LAST = dict(id='a', time_s=0., direction='incoming_to_near')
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
    def test_single_wrist_and_reversed_camera(self):
        self.assertEqual(classify(HIT, INPUT, {}, poses(-20))['wing'], 'backhand')
        self.assertEqual(classify(HIT, INPUT, {}, poses(20))['wing'], 'forehand')
        reverse = dict(INPUT, camera=dict(world_to_camera=[[0, 1, 0]]))
        self.assertEqual(classify(HIT, reverse, {}, poses(20))['wing'], 'backhand')
        self.assertEqual(classify(LAST, INPUT, {}, poses(20, side='far'))['wing'], 'backhand')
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
        self.assertEqual(classify(HIT, inputs, {}, poses(2))['wing'], 'backhand')
        self.assertIsNone(classify(HIT, inputs, {}, [])['wing'])
        tracks = poses(2)
        for _, frame in tracks:
            frame['near'].append(dict(frame['near'][0], track_id='two'))
        self.assertIsNone(classify(HIT, inputs, {}, tracks)['wing'])
        for _, frame in tracks:
            frame['near'][1]['box_xyxy_px'] = [300, 0, 340, 100]
        self.assertEqual(classify(HIT, inputs, {}, tracks)['pose']['track_id'], 'one')

    def test_incoming_only_and_preserve_original(self):
        fits = dict(a=flight(), b=dict(stroke='groundstroke', refined_bounce_s=.5))
        shots = {k: dict(input=INPUT) for k in fits}
        annotate([LAST, HIT], shots, fits, dict(a=[], b=poses(-20)))
        self.assertEqual(display_label(fits['b']['classification']), 'backhand volley')
        self.assertEqual(fits['b']['stroke'], 'groundstroke')
        fits['a']['refined_bounce_s'] = .85
        annotate([LAST, HIT], shots, fits, dict(a=[], b=poses(-20)))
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
        result = classify(HIT, inputs, fit, poses(-22, height=44, x_m=8))
        self.assertEqual(display_label(result), 'backhand overhead')
        low = dict(INPUT, detections=[dict(time_s=.01, pixel=[65, 45])])
        self.assertEqual(display_label(classify(HIT, low, fit, poses(-22, height=44, x_m=8))),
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
