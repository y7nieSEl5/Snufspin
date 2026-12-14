"""Geometry, abstention, serialization and optional integration of the stroke model."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

from shot_attributes import classify
from test_shot_attributes import sample

if importlib.util.find_spec("torch"):
    import torch

    from stroke_net import SwingNet, arm_inputs, decode, infer, load, mirror, sequences


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch stroke model")
class NetTests(unittest.TestCase):
    def test_mirror_network(self):
        x = torch.randn((6, 21, 27), generator=torch.Generator().manual_seed(17))
        x[:, :, 2::3] = (x[:, :, 2::3] > 0).float()
        flipped = mirror(x)
        torch.testing.assert_close(x, mirror(flipped))
        np.testing.assert_allclose(arm_inputs(x[0].numpy()), -arm_inputs(flipped[0].numpy()))
        for checkpoint in ("stroke-all.npz", "stroke-september.npz"):
            net = load(Path(__file__).with_name(checkpoint))
            old = net(x)
            new = net(flipped)
            torch.testing.assert_close(old[:, 0], new[:, 0])
            torch.testing.assert_close(old[:, 1], -new[:, 1])
            torch.testing.assert_close(old[:, 2], new[:, 3])

    def test_pool_hand_separately_and_abstain(self):
        rows = [(i, "p" + str(i % 2), "near", None) for i in range(6)]
        scores = [[0.94, 0.15 if i % 2 else 0.9, 0.99, 0.05] for i in range(6)]
        result, hands = decode(rows, scores, 6)
        self.assertEqual(hands["p1"]["hand"], "left")
        self.assertEqual(hands["p0"]["hand"], "right")
        self.assertEqual(result[1]["stroke"], "backhand")
        self.assertEqual(result[2]["stroke"], "forehand")
        result, hands = decode(rows[:2], scores[:2], 2)
        self.assertIsNone(result[1]["stroke"])
        result, _ = decode(rows[:2], scores[:2], 2, {"p0": "left"})
        self.assertEqual(result[0]["stroke"], "backhand")
        result, _ = decode(rows, [[0.9, 0.5, 0.95, 0.1]] * 6, 6)
        self.assertTrue(all(r["stroke"] is None for r in result))

    def test_mirrored_predictions_exchange_hands_not_strokes(self):
        track, _, pose = sample()
        rows = sequences(track, pose, [0.58, 0.60, 0.62])
        model = SwingNet().eval()
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
            model.layers[-1].bias.copy_(torch.tensor([4.0, 0.0, 4.0]))
            descriptors = torch.tensor(np.stack([arm_inputs(r[3]) for r in rows])).float()
            model.arm_weights.copy_(descriptors.mean(0) * 1000)
        inverted = [(i, p, s, mirror(torch.from_numpy(x)).numpy()) for i, p, s, x in rows]
        normal, _ = infer(model, rows, 3)
        flipped, _ = infer(model, inverted, 3)
        self.assertEqual({normal[0]["hand"], flipped[0]["hand"]}, {"left", "right"})
        self.assertEqual(normal[0]["stroke"], flipped[0]["stroke"])

    def test_no_pose_and_legacy_isolation(self):
        track, calls, pose = sample()
        net = SwingNet().eval()
        result = classify(track, calls, stroke_model=net)
        self.assertEqual([s["time_s"] for s in result["shots"]], [0.1, 0.6])
        self.assertTrue(all(s["stroke"] is None for s in result["shots"]))
        self.assertNotIn("hand_votes", result)
        with self.assertRaises(ValueError):
            classify(track, calls, pose, stroke_model=net, swing_path=True)
        with self.assertRaises(ValueError):
            sequences(track, dict(pose, id="other"), [0.5])
        with self.assertRaises(ValueError):
            sequences(track, dict(pose, timestamps_s=[0.12]), [0.5])

    def test_unknown_hitter_and_ball_dropout(self):
        track, _, pose = sample()
        rows = sequences(dict(track, samples=[]), pose, [0.5])
        self.assertFalse(rows[0][3][:, -3:].any())
        result, _ = decode(rows, [[0.4, 0.9, 0.9, 0.9]], 1)
        self.assertIsNone(result[0])
        for c in pose["frames"]:
            c["near"][0]["visible"] = False
        self.assertEqual(sequences(track, pose, [0.5]), [])
