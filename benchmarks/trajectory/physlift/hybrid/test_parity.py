"""Regression checks for the 60 Hz gate and uncapped path pooling."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from compete import Clip, batch
from features import WIDTH, encode_path, synthetic
from path_net import PathNet
from proposals import project
from tracks import pack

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
            start=np.array([1]),
            stop=np.array([6]),
            offset=np.array([0]),
            a=np.ones(5, bool),
            y=np.zeros((8, 2)),
            known=np.ones(8, bool),
        )
        data.window = lambda a, b: Clip.window(data, a, b)
        x, ix, active, y, known = batch([(data, 3), (data, 6)], 4, "cpu")
        self.assertEqual(ix.tolist(), [[0, 1, 2]])
        self.assertTrue(active.all())
        self.assertFalse(known[-2:].any())
        self.assertTrue((y[-2:] == -1).all())
        net = PathNet().eval()
        scores, _, null = net.paths(x, ix, 8, 2)
        self.assertTrue(torch.isfinite(scores).all())
        self.assertTrue((null[3:] == 1).all())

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
