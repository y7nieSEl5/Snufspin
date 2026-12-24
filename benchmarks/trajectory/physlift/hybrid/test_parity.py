"""Regression checks for the 60 Hz gate and uncapped path pooling."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from compete import Clip, augment_anchors, augment_sources, batch, losses
from dense import tile_points
from features import ACTIVITY, WIDTH, encode_path, synthetic
from path_net import AnchoredPathNet, PathNet, local_support
from proposals import project
from tracks import detectors, pack

CAM = dict(
    position_m=[0, 0, 3],
    world_to_camera=[[0, -1, 0], [0, 0, -1], [1, 0, 0]],
    principal_px=[960, 544],
    focal_px=[1200, 1200],
    image_size_px=[1920, 1088],
)


class TestParity(unittest.TestCase):
    def test_calibration(self):
        t = np.arange(4) / 60
        pixel, _ = project(CAM, [[11.885, 5.485, 0]] * 4)
        x = encode_path(CAM, t, pixel, t)
        np.testing.assert_allclose(x[:, 8:10], 0, atol=1e-6)
        self.assertTrue((x[:, 11] == 1).all())
        shifted = encode_path(dict(CAM, position_m=[3, 2, 3]), t, pixel, t)
        np.testing.assert_allclose(x[:, 2:5], shifted[:, 2:5])
        self.assertFalse(np.allclose(x[:, 5:11], shifted[:, 5:11]))
        sky = encode_path(CAM, t, [[960, 200]] * 4, t)
        self.assertFalse(sky[:, 8:12].any())

    def test_uncapped(self):
        t = np.arange(5) / 60
        frames = [[(100 + i * 90, 600, 1, 0, i == 10) for i in range(11)] for _ in t]
        grid, chunks = pack(CAM, t, frames)
        self.assertEqual(len(chunks), 11)
        self.assertEqual(sum(int(a.sum()) for _, _, a in chunks), len(t))
        swapped = pack(CAM, t, [[(*p[:4], False) for p in f] for f in frames])[1]
        for (_, x, _), (_, z, _) in zip(chunks, swapped, strict=True):
            np.testing.assert_array_equal(x, z)

    def test_temporal_identity(self):
        torch.manual_seed(7)
        net = PathNet().eval()
        x = torch.randn(2, 30, WIDTH)
        ids = torch.arange(30).expand(2, -1)
        y, w, null = net.paths(x, ids, 30)
        torch.testing.assert_close(w.reshape(2, 30).sum(0) + null, torch.ones(30))
        torch.testing.assert_close(net.paths(x.flip(0), ids, 30)[0], y, atol=1e-5, rtol=1e-5)
        # Identical unordered frames; change which fragments share temporal context.
        padded = torch.nn.functional.pad(x, (0, 0, 0, 12))
        pi = torch.nn.functional.pad(ids, (0, 12), value=-1)
        torch.testing.assert_close(net.paths(padded, pi, 30)[0], y, atol=1e-5, rtol=1e-5)
        switched = x.clone()
        switched[:, 15:] = switched.flip(0)[:, 15:]
        self.assertFalse(torch.allclose(net.paths(switched, ids, 30)[0], y))
        torch.testing.assert_close(
            net(x[:1])[0], net.paths(x[:1], ids[:1], 30)[0], atol=1e-5, rtol=1e-5
        )

    def test_mask_and_clipping(self):
        data = SimpleNamespace(
            x=np.ones((5, WIDTH)),
            anchor=np.ones((8, WIDTH)),
            simulated_sources=False,
            start=np.array([1]),
            stop=np.array([6]),
            offset=np.array([0]),
            a=np.ones(5, bool),
            y=np.zeros((8, 2)),
            known=np.ones(8, bool),
        )
        data.window = lambda a, b: Clip.window(data, a, b)
        x, ix, active, y, known, anchor = batch([(data, 3), (data, 6)], 4, "cpu")
        self.assertTrue((y[:, 2] == -1).all())
        self.assertFalse(anchor[1, 2:].any())
        self.assertEqual(ix.tolist(), [[0, 1, 2]])
        self.assertTrue(active.all())
        self.assertFalse(known[-2:].any())
        self.assertTrue((y[-2:] == -1).all())
        net = PathNet().eval()
        scores, _, null = net.paths(x, ix, 8, 2)
        self.assertTrue(torch.isfinite(scores).all())
        self.assertTrue((null[3:] == 1).all())

    def test_joint_loss_with_partially_labeled_net(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pair-example.npz"
            x = np.ones((30, WIDTH), np.float32)
            y = np.zeros((30, 3), np.float32)
            y[:10, 2] = -1
            y[15, 2] = 1
            np.savez(path, x=x, anchor=x, active=np.ones(30, bool), starts=[0],
                     sizes=[30], y=y, known=np.ones(30, bool))
            net = AnchoredPathNet()
            with patch("compete.LENGTH", 30):
                loss = losses(net, [(Clip(path), 0)], np.random.default_rng(42))
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertGreater(net.net_head.weight.grad.abs().sum().item(), 0)

    def test_tiled_floor_and_mass(self):
        labels = np.array([[0, 0, 1]])
        pts = list(
            tile_points((0, 0, 512, 288), [0.149, 0.15, 0.7], [0, 1, 2], [[2, 0, 4.5]], labels)
        )
        self.assertEqual(pts, [[1.0, 0.0, 0.15], [2.0, 0.0, 4.5]])

    def test_real_pool_excludes_weak_and_stale_tiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "b1"
            directory.mkdir()

            def write(path, x, **meta):
                path.write_text(json.dumps(dict(video_sha256="test", blobs=[[[x, 30, 2]]], **meta)))

            write(directory / "candidates.json", 10)
            write(directory / "zoom.json", 60)
            (directory / "peaks.json").write_text("must not be read")
            row = dict(camera=CAM, frame_times_s=[0.0], video_sha256="test")
            tile = root / "b1.tile"
            with (
                patch("tracks.DIR", {"b": root}),
                patch("tracks.Path", side_effect=lambda f: root / f),
            ):
                write(tile, 35)
                with self.assertRaises(ValueError):
                    detectors("b1", row)
                write(tile, 35, floor=0.15)
                frame = detectors("b1", row)[0]
                self.assertEqual(
                    [(p[0], p[3]) for p in frame], [(10, 0.0), (35, 1 / 3), (60, 2 / 3)]
                )

    def test_source_augmentation(self):
        torch.manual_seed(13)
        x = torch.ones(128, 5, WIDTH)
        x[:, 4] = 0
        x[:, :, 40] = 0
        synthetic = torch.arange(128) < 120
        augment_sources(x, synthetic)
        self.assertFalse(x[:, 4].any())
        self.assertFalse(x[120:, :, 40].any())
        self.assertTrue((x[:, :4, 40] == x[:, :1, 40]).all())
        torch.testing.assert_close(x[:120, 0, 40].unique(), torch.tensor([0, 1 / 3, 2 / 3]))

    def test_continuous_anchor(self):
        torch.manual_seed(19)
        base = PathNet().eval()
        joint = AnchoredPathNet()
        joint.initialize(base.state_dict())
        joint.train()
        x = torch.randn(2, 50, WIDTH)
        x[:, 17:22] = 0
        a = joint.anchor(x)
        torch.testing.assert_close(a, base(x))
        self.assertFalse(a.requires_grad)
        b = torch.randn(2, 50, 3, requires_grad=True)
        support = torch.zeros(2, 50, 8)
        support[1] = 1
        combined, weight, live, offset = joint.combine(
            a,
            b,
            support,
            torch.zeros(100),
            torch.zeros(2, 50, ACTIVITY),
            torch.zeros(2, 50, 6),
        )
        self.assertEqual(combined.shape, (2, 50, 3))
        old = AnchoredPathNet(net_events=False)
        loaded = AnchoredPathNet.from_checkpoint(old.state_dict())
        self.assertIsNone(loaded.net_head)
        torch.testing.assert_close(weight, torch.full_like(weight, 0.5))
        torch.testing.assert_close(offset, torch.zeros_like(offset))
        self.assertTrue(live.isfinite().all())
        combined.sum().backward()
        scores = joint.paths(x, torch.arange(100).reshape(2, 50), 100, 2)[0]
        self.assertEqual(scores.shape, (100, 3))
        scores[:, 2].sum().backward()
        self.assertGreater(joint.net_head.weight.grad.abs().sum(), 0)
        self.assertTrue((b.grad > 0).all())
        self.assertTrue(joint.blend[-1].weight.grad.abs().sum() > 0)
        torch.testing.assert_close(joint.anchor(x), a)

    def test_support(self):
        anchor = torch.zeros(2, 40, WIDTH)
        anchor[0, 39, 0] = 1
        anchor[0, 39, 15] = 1
        x = torch.zeros(2, 2, WIDTH)
        x[..., 0] = 1
        s = local_support(anchor, x, torch.tensor([[40, -1], [40, -1]]))
        self.assertFalse(s[1, :, 0].any())
        self.assertFalse(s[0, :, 1:4].any())
        self.assertAlmostEqual(float(s[1, 0, 3]), 1 / 7)
        self.assertEqual(float(s[1, 7, 2]), 0)
        self.assertAlmostEqual(float(s[1, 7, 6]), 1 / 26)

    def test_anchor_augmentation(self):
        n = 200
        records = [(SimpleNamespace(y=range(360)), 0) for _ in range(n)]
        anchor = np.broadcast_to(np.arange(1, n + 1)[:, None, None], (n, 360, 1)).copy()
        clean = anchor.copy()
        augment_anchors(anchor, records, np.random.default_rng(27))
        changed = (anchor != clean).sum(axis=(1, 2))
        dropout = (anchor == 0).any(axis=(1, 2))
        donor = (changed > 0) & ~dropout
        self.assertFalse(donor.any())
        self.assertGreater(dropout.mean(), 0.12)
        self.assertLess(dropout.mean(), 0.25)
        self.assertTrue(((changed[dropout] >= 60) & (changed[dropout] <= 240)).all())

    def test_noise_replaces_existing_pixels(self):
        r = dict(
            camera=CAM,
            fps=60,
            events=[],
            flight_states=[[i, [12, 0, 1]] for i in range(8)],
            samples=[dict(time_s=i / 60, clean=True, pixel=[1, 2]) for i in range(8)],
        )
        _, x = synthetic(r, np.random.default_rng(1))
        self.assertTrue((x[:, 2] > 0.95).all())
        self.assertTrue(x[:, 35:39].any())
        self.assertTrue(np.isfinite(x).all())


if __name__ == "__main__":
    unittest.main()
