import unittest
from unittest.mock import patch

import numpy as np

from snufspin.shot_classification import annotate, display_label
from snufspin.wing import sequence, predict_wings


class WingTest(unittest.TestCase):
    hit = dict(id='b', time_s=1., direction='incoming_to_far')
    inputs = dict(camera=dict(world_to_camera=[[0, -1, 0]]), duration_s=1.,
                  detections=[dict(time_s=0., pixel=[137, 71])])

    def player(self, mirror=False):
        joints = [[71+i*4, 30+i*2, .875] for i in range(17)]
        if mirror:
            joints[5:13] = [[200-joints[i][0], *joints[i][1:]]
                            for i in (6, 5, 8, 7, 10, 9, 12, 11)]
        return dict(visible=True, track_id='one', x_m=1., keypoints=joints,
                    box_xyxy_px=[50, 0, 150, 100])

    def pose(self, mirror=False):
        return dict(timestamps_s=[1.], frames=[dict(near=[self.player(mirror)])])

    def test_mirror_and_track_override(self):
        normal, _ = sequence(self.pose(), self.hit, self.inputs)
        mirrored = dict(self.inputs, detections=[dict(time_s=0., pixel=[63, 71])])
        self.assertTrue(normal[30, 24])
        for hands in [{'near': 'left'}, {'near': 'right', ('near', 'one'): 'left'}]:
            reflected, _ = sequence(self.pose(True), self.hit, mirrored, hands)
            np.testing.assert_array_equal(normal, reflected)

    def test_packaged_weights_and_fallbacks(self):
        self.assertIn('b', predict_wings([self.hit], {'b': self.inputs}, self.pose()))
        for change in [dict(camera=dict(world_to_camera=[[1, .01, 0]])),
                       dict(contact_track_id='partner')]:
            self.assertEqual(predict_wings([self.hit], {'b': dict(self.inputs, **change)}, self.pose()), {})

    def test_rule_outputs_survive_wing_override(self):
        fits = dict(b=dict(stroke='groundstroke', spin=dict(status='rpm_and_class', rpm=540)))
        with patch('snufspin.wing.predict_wings', return_value={'b': dict(wing='backhand')}):
            annotate([self.hit], {'b': dict(input=self.inputs)}, fits, {'b': []}, players=self.pose())
        c = fits['b']['classification']
        self.assertEqual((c['family'], c['style'], c['wing']), ('groundstroke', 'topspin', 'backhand'))
        self.assertEqual(display_label(dict(c, family='volley')), 'backhand volley')
        self.assertEqual(display_label(dict(c, family='overhead', wing='forehand')), 'forehand overhead')

    def test_serve_is_excluded(self):
        fits = dict(b=dict(method='two_arc_ode', stroke='serve',
                           samples=[dict(time_s=.02, position_m=[1, 4, 2.9])]))
        with patch('snufspin.wing.predict_wings', return_value={}) as predict:
            annotate([self.hit], {'b': dict(input=self.inputs)}, fits, {'b': []}, players=self.pose())
        self.assertEqual(predict.call_args.args[0], [])
        self.assertEqual(fits['b']['classification']['family'], 'serve')
        self.assertIsNone(fits['b']['classification']['wing'])
