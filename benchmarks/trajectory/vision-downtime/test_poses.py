"""Check camera orientation and missing observations at the RallyClip input."""

import unittest

from run_poses import choose, sample_indices, slot_rows


def player(x, y, bottom):
    return dict(visible=True, x_m=x, y_m=y, box_xyxy_px=[20, 100, 60, bottom],
                keypoints=[[32, 120, .75]] * 17, confidence=.9)


class PoseTests(unittest.TestCase):
    def test_sampling_uses_first_frame_at_or_after_each_tick(self):
        times = [0., .19, .205, .39, .4, .599, .61]
        self.assertEqual(list(sample_indices(times, 5)), [0, 2, 4, 6])

    def test_far_camera_swaps_sides_and_rescales_only_coordinates(self):
        frame = dict(near=[dict(visible=False)], far=[player(24, 4, 240)])
        data = dict(frames=[frame], width=960, height=544, camera_end="far")
        feature = dict(screen_width=1920, screen_height=1080)
        _, slots = next(slot_rows(data, [0], feature))
        self.assertIsNone(slots["far"])
        pose = slots["near"]
        self.assertEqual(pose["keypoints"][0, 0], 64)
        self.assertAlmostEqual(pose["box"][3], 240 * 1080 / 544, places=4)
        self.assertEqual(pose["conf"][0], .75)
        self.assertEqual(pose["box_conf"], .9)

    def test_doubles_ranking_and_visible_partner_fallback(self):
        central = player(24, 5, 300)
        wide = player(18, 1, 340)
        self.assertIs(choose([central, wide], False), central)
        self.assertIs(choose([central, wide], True), wide)
        self.assertIs(choose([central, wide], True, preferred=0), central)
        self.assertIs(choose([dict(visible=False), wide], True, preferred=0), wide)
        self.assertEqual(choose([central, player(16, 5.5, 330)], False)["x_m"], 16)
