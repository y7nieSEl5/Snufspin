import math
import unittest

import numpy as np

from joint_direction import direction
from joint_gates import uninterrupted
from joint_paths import Segment, decode, transition


def segment(t, x, vx, y=0.0, vy=0.0, reward=2.0, hand=0.0):
    xy = np.array([x, y], float)
    v = np.array([vx, vy], float)
    return Segment([], t, t + 0.05, xy, xy + v * 0.05, v, reward, hand)


def track(reverse=False):
    times = np.arange(61) / 30
    return dict(
        frame_times_s=times.tolist(),
        camera=dict(
            position_m=[-6, 5, 3],
            world_to_camera=[[0, 1, 0], [0, 0, -1], [1, 0, 0]],
            image_size_px=[1920, 1088],
            principal_px=[960, 544],
            focal_px=[1200, 1200],
        ),
        samples=[
            dict(time_s=float(t), pixel=[960 + 300 * (abs(t - 1) if reverse else t - 1), 450])
            for t in times
        ],
    )


class GraphTests(unittest.TestCase):
    def test_lookahead(self):
        a = segment(0, 0, 10)
        b = segment(0.1, 1, 10)
        distractor = segment(0.1, 8, 10, reward=2.5)
        c = segment(0.2, 2, 10)
        result = decode([[a], [distractor, b], [c]], "graph")
        self.assertEqual([id(s) for s, _ in result], list(map(id, [a, b, c])))

    def test_unsupported_restart(self):
        a = segment(0, 0, 10)
        b = segment(0.5, 6, 10)
        self.assertTrue(math.isinf(transition(a, b, "graph")[0]))
        self.assertEqual([v for _, v in decode([[a], [], [b]], "physics")], ["start", "start"])
        self.assertFalse(decode([[], [segment(0, 3, 1, reward=0.0)]], "graph"))

    def test_impulses_and_pose_fallback(self):
        a = segment(0, 0, 16)
        b = segment(0.1, 0.8, -16)
        self.assertEqual(transition(a, b, "physics")[1], "hit")
        self.assertEqual(transition(a, b, "player"), transition(a, b, "physics"))
        b.hand = 1.0
        self.assertLess(transition(a, b, "player")[0], transition(a, b, "physics")[0])
        down = segment(0, 0, 5, vy=12)
        up = segment(0.1, 0.5, 5, y=0.7, vy=-9)
        self.assertEqual(transition(down, up, "physics")[1], "bounce")
        self.assertEqual(
            transition(down, segment(0.1, 0.5, 5, y=1.2, vy=12), "physics")[1], "flight"
        )

    def test_direction_and_absent_evidence(self):
        direct, turn = track(), track(True)
        self.assertGreater(direction(direct)[30, 19], 0.9)
        self.assertLess(direction(turn)[30, 19], -0.9)
        self.assertTrue(uninterrupted(direct, 1.0))
        self.assertFalse(uninterrupted(turn, 1.0))
        turn["samples"] = []
        self.assertFalse(direction(turn).any())
        self.assertFalse(uninterrupted(turn, 1.0))

    def test_measured_only_and_no_pose(self):
        from joint_paths import build

        tr = dict(track(), id="fixture", video_sha256="fixture")
        frames = [[[*s["pixel"], 1.0]] for s in tr["samples"]]
        frames[20:25] = [[] for _ in range(5)]
        ordinary = dict(video_sha256="fixture", blobs=frames)
        weak = dict(video_sha256="fixture", weak=[[] for _ in frames], different=0)
        zoom = dict(video_sha256="fixture", blobs=[[] for _ in frames])
        result = build(tr, ordinary, weak, zoom)
        self.assertEqual(result["player"], result["physics"])
        for name in ("graph", "physics", "player"):
            samples = result[name]["samples"]
            self.assertTrue(samples)
            times = [s["time_s"] for s in samples]
            self.assertEqual(times, sorted(set(times)))
            for s in samples:
                i = tr["frame_times_s"].index(s["time_s"])
                self.assertEqual(s["pixel"], frames[i][0][:2])
        with self.assertRaises(ValueError):
            build(tr, ordinary, weak, dict(zoom, video_sha256="other"))

    def test_preserve_calls_and_masks(self):
        from joint_replay import score

        ref = dict(truth=[1., 3.], approx_s=[4.], unknown_s=[[5., 6.]])
        self.assertEqual(score(ref, [1.], [3., 4., 5.])["extras"], 0)
        with self.assertRaises(ValueError):
            score(ref, [1.], [1.1])
