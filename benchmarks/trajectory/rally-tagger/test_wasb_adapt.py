"""CPU-only checks for stereo supervision, replay, optional cues and review."""

import io
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from adapt_score import original_misses, pose_calls
from contact_geometry import evidence
from contact_pose_trial import wrist_times
from correction_batch import picks
from open_corrections import asset, get_asset
from wasb_adapt import inputs, objective, prepare, video_row
from wasb_replay_head import batches


class WasbAdaptTest(unittest.TestCase):
    def test_train_boundary(self):
        for key in ("train3", "train4", "v4"):
            with self.assertRaises(ValueError):
                prepare(key, None)
        with self.assertRaises(ValueError):
            video_row("unknown")

    def test_stride_and_partial_batch(self):
        for n in range(22):
            result = []
            for start, windows in batches(enumerate(range(n)), 4):
                self.assertEqual(start, len(result))
                result.extend(windows)
            self.assertEqual(result, [(i, i + 1, i + 2) for i in range(n - 2)])

    def test_rgb_order(self):
        x = torch.zeros((1, 3, 1, 1, 3), dtype=torch.uint8)
        x[0, 1, 0, 0, 2] = 255
        self.assertEqual(inputs(x).shape, (1, 9, 1, 1))
        self.assertEqual(int(inputs(x).flatten().argmax()), 5)

    def test_teacher_and_missing_planes(self):
        xy = torch.tensor([[[6.0, 6.0], [-100.0, -100.0], [-100.0, -100.0]]])
        teacher = torch.full((1, 3, 12, 12), -4.0)
        logits = teacher.clone().requires_grad_()
        objective(logits, teacher, xy).backward()
        self.assertLess(logits.grad[0, 0, 6, 6], 0)
        self.assertEqual(logits.grad[0, 0, 0, 0], 0)
        self.assertEqual(logits.grad[:, 1:].count_nonzero(), 0)
        changed = teacher.clone()
        changed[0, 1, 0, 0] = 1
        changed.requires_grad_()
        objective(changed, teacher, xy).backward()
        self.assertGreater(changed.grad[0, 1, 0, 0], 0)

    def test_optional_evidence(self):
        frames = {
            "frame_times_s": [0.0, 0.3, 0.6, 0.9, 1.2],
            "probabilities": [[0.56], [0], [0.41], [0], [0.31]],
        }
        self.assertEqual(pose_calls(frames, []), [0.0])
        self.assertEqual(pose_calls(frames, [0.65, 1.2]), [0.0, 0.6])
        ref = {"unknown_s": [], "approx_s": []}
        self.assertEqual(
            original_misses([0.0, 0.6, 0.9, 1.2], {"original": frames}, [0.91], ref), [3]
        )

    def test_proximity_requires_a_visible_wrist_and_matching_clip(self):
        track = {"video_sha256": "a", "id": "v4", "samples": [{"time_s": 0.2, "pixel": [70, 90]}]}
        p = {"visible": True, "box_xyxy_px": [0, 0, 100, 100], "keypoints": [[70, 90, 0.6]] * 11}
        report = {
            "video_sha256": "a",
            "id": "v4",
            "timestamps_s": [0.21, 0.6],
            "frames": [{"near": [p], "far": []}] * 2,
        }
        self.assertEqual(wrist_times(track, None), [])
        self.assertEqual(wrist_times(track, report), [0.21])
        p["visible"] = False
        self.assertEqual(wrist_times(track, report), [])
        with self.assertRaises(ValueError):
            wrist_times(track, dict(report, video_sha256="b"))

    def test_motion_check(self):
        times = np.arange(-12, 13) / 60
        points = np.column_stack((100 + 400 * abs(times), 50 + times * 150))
        kind, speed = evidence(0.0, times, points)
        self.assertEqual(kind, "turn")
        self.assertAlmostEqual(speed, 800)
        self.assertEqual(evidence(0.2, times, points)[0], "sparse")
        points[:, 0] = 100 + times * 400
        self.assertEqual(evidence(0.0, times, points)[0], "smooth")
        points[times > 0, 1] += 80
        self.assertEqual(evidence(0.0, times, points)[0], "apart")

    def test_correction_priority(self):
        raw = [[[50, 50, 0.9], [52, 51, 0.8]]]
        args = (raw, [[]], [100, 100])
        proposal, options = picks(0, {}, {}, *args)
        self.assertIsNone(proposal)
        self.assertEqual(picks(0, {}, {}, *args, extended=[20, 20])[0]["source"], "extend")
        self.assertEqual(len(options), 1)
        self.assertEqual(picks(0, {}, {0: [50, 50]}, *args)[0]["source"], "adapted")
        first, options = picks(0, {0: [49, 49]}, {0: [50, 50]}, *args)
        self.assertEqual(first["source"], "bridge")
        self.assertEqual(len(options), 1)

    def test_local_viewer_transport(self):
        for name in ("../review.json", "images/../../x-1.jpg", "images/abc-1.jpg\n", "images/x.pt"):
            self.assertFalse(asset(name))
        stream = SimpleNamespace(
            stdin=io.BytesIO(),
            stdout=io.BytesIO((3).to_bytes(8, "big") + b"abc" + (4).to_bytes(8, "big") + b"x"),
        )
        self.assertEqual(get_asset(stream, "images/v4-33.jpg"), b"abc")
        with self.assertRaises(EOFError):
            get_asset(stream, "review.json")
        with self.assertRaises(ValueError):
            get_asset(stream, "../review.json")
