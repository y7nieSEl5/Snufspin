import unittest

import numpy as np
import torch

from activity_context import activity, supervision
from compete import refine_hits
from features import WIDTH
from path_net import court_ownership


class ActivityTests(unittest.TestCase):
    def test_activity_in_ball_gap_and_pose_gap(self):
        t = np.arange(15) / 60
        frames = []
        for i in range(len(t)):
            joints = np.tile([0.0, 0.0, 1.0], (17, 1))
            joints[11:13, 1] = 20
            joints[9, 0] = i * 2
            p = dict(
                visible=True,
                track_id="one",
                x_m=i / 30,
                y_m=0,
                keypoints=joints,
                box_xyxy_px=[0, 0, 40, 80],
            )
            frames.append(dict(near=[p], far=[dict(p, x_m=18)]))
        a = activity(dict(timestamps_s=t, frames=frames), np.r_[t, 1.0])
        np.testing.assert_allclose(a[8, [1, 2, 3, 5, 16]], [0.25, 0.5, 1, 0.1875, 1])
        self.assertFalse(a[-1].any())

    def test_unknown_and_offset_sign(self):
        grid = np.arange(60) / 60
        known = grid > 0.3
        live, shift = supervision(grid, [0.45], known)
        self.assertTrue(np.isnan(shift[:19]).all())
        self.assertGreater(shift[20], 0)
        self.assertLess(shift[35], 0)
        self.assertEqual(live[-1], -1)
        scores = np.zeros(60)
        scores[20] = 0.92
        self.assertEqual(np.argmax(refine_hits(scores, np.nan_to_num(shift))), 27)

    def test_separate_stream_ownership(self):
        anchor = torch.zeros(1, 4, WIDTH)
        anchor[0, 1, [0, 11, 36]] = 1
        x = torch.zeros(2, 1, WIDTH)
        x[:, 0, [0, 38]] = 1
        result = court_ownership(anchor, x, torch.tensor([[1], [1]]), torch.tensor([0.3, 0.4]))
        torch.testing.assert_close(result[0, 1], torch.tensor([1.0, 0, 1, 0, 0.7, 0]))
        self.assertFalse(result[0, 0].any())


if __name__ == "__main__":
    unittest.main()
