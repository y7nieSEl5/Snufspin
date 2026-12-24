import unittest

import numpy as np
import torch

from data import labels
from infer import shots
from model import Rally, objective
from proposals import DIM, K, encode, project
from score import budget, matches, peaks

CAM = dict(
    position_m=[0, 0, 0],
    world_to_camera=np.eye(3).tolist(),
    principal_px=[960, 544],
    focal_px=[1200, 1200],
    image_size_px=[1920, 1088],
)


class TestHybrid(unittest.TestCase):
    def test_identity_never_enters_features(self):
        t = np.arange(12) / 60

        def record(label):
            return encode(
                CAM,
                t,
                [[(900 + i, 540, 41, 0, label), (820, 480, 1, 1, False)] for i in range(len(t))],
            )

        a, b = record(True), record(False)
        np.testing.assert_array_equal(a["x"], b["x"])
        np.testing.assert_array_equal(a["tracks"], b["tracks"])
        self.assertTrue(np.all(a["identity"] != K))
        self.assertTrue(np.all(b["identity"] == K))
        self.assertLess(a["x"][:, :, 14].max(), 1)
        np.testing.assert_allclose(project(CAM, [[0, 0, 10]])[0], [[960, 544]])

    def test_gap_and_missing(self):
        out = encode(
            CAM, [0, 0.02, 0.04, 0.18], [[(900, 540, 1, 0, True)], [], [], [(900, 540, 1, 0, True)]]
        )
        self.assertNotEqual(out["tracks"][0, 0], out["tracks"][3, 0])
        self.assertEqual(out["identity"][1], K)

    def test_permutation_and_empty(self):
        torch.manual_seed(99)
        net = Rally().eval()
        x = torch.randn(1, 8, K, DIM)
        x[..., 0] = 1
        x[:, :2] = 0
        event, assoc = net(x)
        a, b = net(x.flip(2))
        torch.testing.assert_close(a, event, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(b[..., :K].flip(2), assoc[..., :K], atol=1e-5, rtol=1e-5)
        self.assertTrue(torch.all(assoc[:, :2].argmax(2) == K))
        self.assertTrue(torch.isfinite(event).all())

    def test_masked_heads(self):
        y = torch.tensor(labels(np.arange(10) / 30, [0.1]))[None]
        events = torch.zeros_like(y, requires_grad=True)
        assoc = torch.zeros(1, 10, K + 1, requires_grad=True)
        objective((events, assoc), y, torch.full((1, 10), -1)).backward()
        self.assertEqual(float(events.grad[:, :, 1:].abs().sum()), 0)
        self.assertEqual(float(assoc.grad.abs().sum()), 0)
        self.assertGreater(float(events.grad[:, :, 0].abs().sum()), 0)

    def test_shot_bridge(self):
        t = np.arange(61) / 60
        record = dict(t=t, pixels=np.zeros((61, K, 2)))
        pred = dict(association=np.zeros((61, K + 1)))
        events = [
            dict(kind=kind, time_s=u) for kind, u in (("hit", 0), ("bounce", 0.6), ("hit", 1))
        ]
        self.assertEqual(len(list(shots("k", CAM, record, pred, events))), 1)
        pred["association"][:, -1] = 1
        self.assertFalse(list(shots("k", CAM, record, pred, events)))

    def test_pairing_and_budget(self):
        self.assertEqual(matches([0.1, 0.25], [0.17, 0.27]), [0.1, 0.25])
        self.assertEqual(len(matches([0.1, 0.25], [0.17])), 1)
        self.assertEqual(budget({"k": [0.1]}, [(0.9, "k", 1), (0.8, "k", 0.1)], 0), 0)
        np.testing.assert_array_equal(
            peaks(np.array([0, 0.1, 0.2, 0.4]), np.array([1.0, 0, 0.9, 1.0])), [0, 3]
        )


if __name__ == "__main__":
    unittest.main()
