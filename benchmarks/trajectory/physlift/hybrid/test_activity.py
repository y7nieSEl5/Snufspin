import unittest
from unittest.mock import patch

import numpy as np
import torch

from activity_context import activity, net_targets, supervision
from hand_toss import serve_arc, serve_window, partner_arc, throw_path
from compete import HAND_TOSS_TIMING, contact_offset, refine_hits
from features import CONTACT_RADIUS, WIDTH
from path_net import court_ownership
from tracks import inject_neighbor, latch_anchor, neighboring_track
from test_parity import CAM


class ActivityTests(unittest.TestCase):
    def test_serve_arc_and_cropped_opening(self):
        rng = np.random.default_rng(32)
        position = [0.2, 6, 2.75]
        row = dict(
            events=[dict(kind="hit", time_s=0.6, position_m=position)],
            fps=30,
            flight_states=[[18, []]],
        )
        lead, start = serve_window(row, rng)
        duration = 0.6 + lead / 30 - start
        self.assertTrue(1 <= duration <= 1.8)
        self.assertGreater(start, 0)
        xyz = serve_arc(position, np.linspace(0, duration, 100), duration)
        np.testing.assert_allclose(xyz[-1], position)
        self.assertGreater(xyz[-2, 2], xyz[-1, 2])
        row["flight_states"].insert(0, [0, []])
        self.assertIsNone(serve_window(row, rng))

    def test_partner_throw(self):
        start = np.array([0.0, 5.0])
        rng = np.random.default_rng(9)
        for _ in range(100):
            duration, delta = partner_arc(start, rng)
            path = throw_path(start, delta, duration, np.array([0.0, duration / 2, duration]))
            self.assertTrue(3 <= np.linalg.norm(path[-1] - path[0]) <= 15)
            self.assertGreater(path[1, 2], path[0, 2])
            self.assertLessEqual(np.linalg.norm(delta) / duration, 10.001)

    def test_net_coverage(self):
        row = dict(
            events=[dict(kind="net", time_s=0.4), dict(kind="net", time_s=0.8, uncertain_s=0.15)],
            coverage_s={"net": [[0.2, 1.0]]},
        )
        targets = net_targets(np.array([0.0, 0.4, 0.8, 1.1]), row)
        np.testing.assert_array_equal(targets, [-1, 1, -1, -1])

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

    def test_outward_offsets_only_at_source_edges(self):
        shifts = np.zeros(4500)
        shifts[[0, 199, 200, 480, 4299, 4300, 4380, 4499]] = [
            0.05, -0.05, -0.05, 0.05, 0.05, 0.05, 0.057, -0.05
        ]
        guarded = contact_offset(shifts, "soft0to35_guarded")
        expected = shifts.copy()
        expected[[199, 4300, 4380]] = 0
        np.testing.assert_allclose(guarded, expected)
        scores = np.zeros_like(shifts)
        scores[4380] = 0.888
        self.assertEqual(np.argmax(refine_hits(scores, guarded / CONTACT_RADIUS)), 4380)
        np.testing.assert_allclose(contact_offset(shifts, "soft0to35"), shifts)

    def test_hand_toss_peak_timing(self):
        scores = np.zeros(900)
        peaks = [199, 200, 300, 400, 500, 600, 699, 700]
        # Check both sides of each guard boundary before decoding isolated peaks.
        shifts = np.zeros_like(scores)
        shifts[peaks] = [-.070, -.070, -.035, .030, .0525, -.0525, .070, .070]
        applied = contact_offset(shifts, HAND_TOSS_TIMING)
        np.testing.assert_allclose(
            applied[peaks], [0, -.070, 0, 0, .02625, -.02625, .070, 0]
        )
        scores[peaks[1:-1]] = .95
        refined = refine_hits(scores, applied / CONTACT_RADIUS)
        np.testing.assert_array_equal(np.flatnonzero(refined), [196, 300, 400, 502, 598, 703])

    def test_neighbor_projection_and_anchor(self):
        t = np.arange(121) / 60
        donor = dict(
            fps=30,
            flight_states=[(j, [40.0, 0.0, 1.0]) for j in range(61)],
            samples=[dict(time_s=j / 30, clean=True) for j in range(61)],
            events=[dict(kind="hit", time_s=1.0)],
        )
        left, right = [
            neighboring_track(CAM, t, donor, direction * 16, np.random.default_rng(2))
            for direction in (-1, 1)
        ]
        np.testing.assert_array_equal(left[0], np.arange(0, 121, 2))
        np.testing.assert_allclose(right[1] - left[1], np.tile([-960.0, 0.0], (61, 1)))
        np.testing.assert_allclose(left[2], [1])
        self.assertIsNone(neighboring_track(CAM, t, donor, 100, np.random.default_rng(2)))
        ix, xy, _ = right
        keep = (ix >= 10) & ((ix < 40) | (ix >= 80)) & (ix < 110)
        anchor = np.full((len(t), WIDTH), 99.0, dtype=np.float32)
        latch_anchor(anchor, CAM, t, t, np.zeros((len(t), 2, 4)), ix[keep], xy[keep])
        np.testing.assert_allclose(anchor[[0, 60, 120]], 99.0)
        np.testing.assert_allclose(anchor[[10, 90], 0], 1.0)

    def test_decoy_is_inactive_even_at_a_host_hit(self):
        t = np.arange(12) / 60
        host_point = (960.0, 544.0, 2.0, 0.0, True)
        frames = [[host_point] for _ in t]
        neighbor = (np.arange(len(t)), np.tile([300.0, 250.0], (len(t), 1)), np.array([t[6]]))
        with (
            patch("tracks.neighbor_pool", [{"rally_id": "other"}], create=True),
            patch("tracks.masses", [2.0], create=True),
            patch("tracks.neighboring_track", return_value=neighbor),
        ):
            injected = inject_neighbor(4, dict(camera=CAM, rally_id="host"), t, frames)
        self.assertTrue(14 <= abs(injected[3]) <= 18)
        for frame in frames:
            self.assertCountEqual(frame, [host_point, (300.0, 250.0, 2.0, 0.0, False)])

    def test_soft_offset(self):
        seconds = np.array([0, 0.015, 0.035, 0.0525, 0.07, 0.14])
        expected = [0, 0, 0, 0.02625, 0.07, 0.14]
        np.testing.assert_allclose(contact_offset(seconds), expected)
        np.testing.assert_allclose(contact_offset(-seconds), -np.array(expected))
        np.testing.assert_array_equal(
            contact_offset(seconds, "hard35"), np.where(seconds > 0.035, seconds, 0)
        )
        np.testing.assert_allclose(contact_offset(seconds, "soft0to35")[2:], seconds[2:])
        np.testing.assert_array_equal(contact_offset(seconds, "full"), seconds)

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
