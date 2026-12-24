import unittest

import numpy as np

from snufspin.rally_overlay import (
    FAR, HEIGHT, HISTORY_Y, MARGIN, NEAR, ROW_H, ROWS, WIDTH,
    RallyOverlay, hitter_side, mini,
)


def camera(sign):
    return dict(position_m=[0, 5, 2], world_to_camera=[[0, -sign, 0], [0, 0, -1], [sign, 0, 0]],
                principal_px=[960, 544], focal_px=[500, 500], image_size_px=[1920, 1088])


def sample(sides, untimed_xy=(18, 6, .033), review_only=(), extra=()):
    hits, shots, results = [], {}, {}
    for i, side in enumerate(sides):
        direction = 'incoming_to_far' if side == 'N' else 'incoming_to_near'
        hits.append(dict(id=i, time_s=1 + 2*i, direction=direction))
        shots[i] = dict(input=dict(camera=camera(1), duration_s=1, detections=[]))
        results[i] = dict(refined_bounce_s=.5 if i == 0 else None, landing_m=[18, 6, .033] if i == 0 else untimed_xy,
                          samples=[], speed_kmh=60+i, stroke='volley',
                          spin={'class': 'topspin', 'rpm': 500})
    if extra:
        results[0]['additional_bounces'] = extra
    for i in review_only:
        results[i]['classification'] = dict(review_only='continuing_after_bounce')
    return RallyOverlay(hits, shots, results, 60)


class TestRallyOverlay(unittest.TestCase):
    def render(self, replay, t):
        image = np.zeros((1088, 1920, 3), np.uint8)
        call, active = replay.draw(image, t)
        return image, call, active

    def test_unresolved_persistent_contact_does_not_invent_side_or_hide_next(self):
        hits = [dict(id=i, time_s=i, direction=direction, persistent=True)
                for i, direction in enumerate(['unknown', 'incoming_to_near'])]
        shots = {i: dict(input=dict(camera=camera(1), duration_s=1, detections=[])) for i in range(2)}
        fits = {i: dict(refined_bounce_s=None, landing_m=None, samples=[], speed_kmh=None,
                        spin={}, classification=None) for i in range(2)}
        replay = RallyOverlay(hits, shots, fits, 30)
        _, call, _ = self.render(replay, .5)
        self.assertEqual(call.side, 'unknown')
        self.assertEqual(call.view.speed, '--')
        self.assertEqual(replay.history[1], ((), ()))
        self.assertEqual(self.render(replay, 1.2)[1].side, 'far')

    def test_camera_relative_sides(self):
        for sign in (-1, 1):
            self.assertEqual(hitter_side('incoming_to_far', camera(sign)), 'near' if sign == 1 else 'far')
            self.assertEqual(hitter_side('incoming_to_near', camera(sign)), 'far' if sign == 1 else 'near')
        self.assertEqual(mini([0, 0], True), mini([23.77, 10.97], False))

    def test_always_visible_and_hold_until_next_start(self):
        replay = sample('NF')
        def panel(im):
            return im[MARGIN:MARGIN+HEIGHT, MARGIN:MARGIN+WIDTH]
        pre, call, active = self.render(replay, 0)
        self.assertTrue(panel(pre).any())
        self.assertIsNone(call)
        first, call, active = self.render(replay, 1.9)
        self.assertTrue(active)
        self.assertEqual(call.color, NEAR)
        gap, call, active = self.render(replay, 2.8)
        self.assertFalse(active)
        self.assertEqual(call.view.speed, '60.0')
        np.testing.assert_array_equal(panel(gap), panel(first))
        second, call, active = self.render(replay, 3.2)
        self.assertEqual(call.color, FAR)
        self.assertEqual(call.view.speed, '61.0')
        self.assertEqual(call.view.stroke, 'VOLLEY')
        np.testing.assert_allclose(panel(second)[HISTORY_Y:HISTORY_Y+ROW_H, 1:WIDTH//2-1],
                                      .82 * replay.tiles[0], atol=.51)

    def test_limits_are_independent_and_shots_need_not_alternate(self):
        replay = sample('NNFNNNFNN')
        self.assertEqual(ROWS, 4)
        recent = replay._left(8, 17.4)
        for col, expected in enumerate(((7,5,4,3), (6,2))):
            for row, shot in enumerate(expected):
                y = HISTORY_Y + row * ROW_H
                x = col * WIDTH//2
                np.testing.assert_array_equal(recent[y:y+ROW_H, x+1:x+WIDTH//2-1], replay.tiles[shot])

    def test_timed_bounce_only_and_backward_seek(self):
        replay = sample('NFN')
        self.assertEqual(replay.bounce_times, [1.5])
        _, (x, y), color = replay.dots[0]
        self.assertEqual(color, NEAR)
        before = replay._right(0, 1.45, False)
        self.assertFalse(np.array_equal(before[y, x], NEAR))
        after = replay._right(0, 1.5, True)
        np.testing.assert_array_equal(after[y, x], NEAR)
        self.assertIsNone(replay.calls[1].view.contact)
        later = replay._right(2, 5.5, False)
        np.testing.assert_array_equal(later[y, x], NEAR)
        np.testing.assert_array_equal(replay._right(0, 1.45, False), before)

    def test_untimed_landing_does_not_change_either_panel_or_the_scene(self):
        with_estimate = sample('NF', (8, 4, .033))
        without = sample('NF', None)
        for t in (3, 3.3, 3.99, 4.6):
            np.testing.assert_array_equal(self.render(with_estimate, t)[0], self.render(without, t)[0])

    def test_second_bounce_has_no_extra_hit_and_keeps_its_own_time(self):
        replay = sample('NF', extra=[dict(time_s=.9, landing_m=[20, 6, .033])])
        self.assertEqual(replay.bounce_times, [1.5, 1.9])
        self.assertEqual(len(replay.calls), 2)
        _, (x, y), color = replay.dots[1]
        self.assertEqual(color, NEAR)
        self.assertFalse(np.array_equal(replay._right(0, 1.89, True)[y, x], NEAR))
        np.testing.assert_array_equal(replay._right(0, 1.9, True)[y, x], NEAR)

    def test_no_early_ring_on_either_surface(self):
        replay = sample('N')
        before = self.render(replay, 1.49)[0]
        just_before = self.render(replay, 1.49999)[0]
        np.testing.assert_array_equal(before, just_before)
        at_contact = self.render(replay, 1.5)[0]
        for area in (np.s_[300:, :], np.s_[:300, 1500:]):
            region = at_contact[area]
            orange = (region[:, :, 2] > 210) & (region[:, :, 1] > 115) & (region[:, :, 0] < 100)
            self.assertTrue(orange.any())
        np.testing.assert_array_equal(self.render(replay, 1.49999)[0], before)

    def test_solid_fit_and_unconnected_debug_points(self):
        overlay = sample('N')
        view = overlay.calls[0].view
        view.projected = [[(0., (600, 400)), (.05, (800, 400))], []]
        view.measured = [[(.04, (600, 600)), (.05, (1100, 600))], []]
        image = self.render(overlay, 1.05)[0]
        self.assertTrue(image[400, 600:801, 0].all())
        self.assertFalse(image[590:610].any())
        overlay.debug_detections = True
        debug = self.render(overlay, 1.05)[0]
        self.assertTrue(debug[590:610, 590:610].any())
        self.assertTrue(debug[590:610, 1090:1110].any())
        self.assertFalse(debug[590:610, 610:1090].any())

    def test_review_only_events_do_not_advance_history(self):
        replay = sample('NFN', review_only=[1])
        self.assertEqual(replay.starts, [1, 5])
        self.assertEqual(self.render(replay, 3.5)[1].number, 1)
        self.assertEqual(self.render(replay, 5.5)[1].number, 2)
        self.assertEqual(replay.history[1], ((0,), ()))

    def test_empty_clip(self):
        _, call, active = self.render(sample(''), 5)
        self.assertIsNone(call)
        self.assertFalse(active)


if __name__ == '__main__':
    unittest.main()
