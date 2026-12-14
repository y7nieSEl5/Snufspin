"""Invariants for motion-only and detector-backed contact recovery."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from impact_ablation import variants
from impact_apply import use_motion
from impact_fusion import fill
from impact_guard import cautious
from impact_motion import bright, read
from impact_paths import clusters, proposals
from impact_peaks import maxima
from impact_rank import features, model, scores, training
from impact_review import prefill
from impact_score import mean
from impact_stereo import one_sided
from impact_train import adverse
from impact_transit import votes
from overlap_audio import match


class ImpactTest(unittest.TestCase):
    def test_time_plane_and_spatial_scale(self):
        logits = torch.full((2, 3, 12, 20), -10.0)
        logits[1, 2, 5, 7] = 4
        a = maxima(logits, (40, 24)).numpy()
        frames = proposals(a)
        self.assertEqual([len(f) for f in frames], [0, 0, 0, 1])
        self.assertEqual(frames[3][0][:2], [14.5, 10.5])
        self.assertGreater(frames[3][0][2], 0.95)

    def test_consolidate_peaks(self):
        peaks = clusters([[10, 9, 0.9], [12, 11, 0.9], [30, 50, 0.8]])
        self.assertEqual(len(peaks), 2)
        np.testing.assert_allclose(peaks[0], [11, 10, 0.9, 1.8])

    def test_constant_markings_and_short_glints(self):
        data = torch.zeros(17, 1, 48, 64)
        data[:, :, 5:9, :] = 180
        data[7, :, 21:24, 27:30] = 170
        top = bright(data)
        self.assertEqual(top.shape, (9, 24, 3))
        self.assertEqual(int(torch.argmax(top[:, 0, 2])), 3)
        self.assertEqual(top[3, 0, :2].tolist(), [28, 22])
        self.assertEqual(top[4, :, 2].max(), 0)

    def test_consistent_flight_and_no_extrapolation(self):
        times = np.arange(15) / 60
        points = np.zeros((15, 2, 4), np.float32)
        points[:, 0] = [12, 8, 100, 0]
        points[:, 1, 0] = np.arange(15) * 8 + 100
        points[:, 1, 1:] = [200, 88, 0]
        points[4, 1] = 0
        support = votes(times, points)
        self.assertEqual(support[:, 0].sum(), 0)
        self.assertEqual(support[4, 1], 0)
        self.assertEqual((support[:, 1] > 0).sum(), 14)

    def test_missing_candidates_and_training_boundary(self):
        for k in ("train3", "v4", "unknown"):
            with self.assertRaises(ValueError):
                training(k)
        xy, x, valid = features(
            np.arange(15) / 60, [[] for _ in range(15)], np.zeros((15, 24, 3), np.float32)
        )
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x.shape[-1], 19)
        self.assertTrue(all(not f for f in scores(model().eval(), xy, x, valid)))

    def test_non_competitor_and_unlabeled_logits(self):
        x = torch.zeros(1, 3, 18, 18)
        x[0, 0, 17, 17] = 4
        x.requires_grad_()
        xy = torch.tensor([[[4.0, 4.0], [-100.0, -100.0], [-100.0, -100.0]]])
        adverse(x, xy).backward()
        self.assertGreater(x.grad[0, 0, -1, -1], 0)
        self.assertEqual(x.grad[0, 0, 4, 4], 0)
        self.assertEqual(x.grad[:, 1:].count_nonzero(), 0)

    def test_endpoints_are_measured(self):
        t = np.arange(20) / 60
        xyz = np.column_stack([20 * t, 4 + t, 1 + t - 4 * t**2])
        support = one_sided((t, xyz, np.zeros(len(t))), np.arange(24) / 60)
        self.assertIn(0, support)
        self.assertIn(19, support)
        self.assertNotIn(20, support)
        self.assertFalse(one_sided((t, xyz, np.full(len(t), 0.2)), t))

    def test_alignment_control(self):
        a = np.random.default_rng(42).normal(size=1050)
        lag, peak, rival = match(a, a[100:900], 0, step=10)
        self.assertEqual(lag, 10)
        self.assertAlmostEqual(peak, 1.0)
        self.assertLess(rival, 0.25)

    def test_cache_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.npz"
            np.savez(path, peaks=np.zeros((4, 24, 3)), video_sha256="first")
            with self.assertRaises(ValueError):
                read({"frame_times_s": [1, 2, 3, 4], "video_sha256": "second"}, path)

    def test_priority_and_identity(self):
        a = {
            "frame_times_s": [0.0, 0.1],
            "samples": [{"time_s": 0.0, "pixel": [1, 2]}],
            "camera": {},
            "video_sha256": "a",
        }
        b = dict(a, samples=[{"time_s": 0.0, "pixel": [8, 2]}, {"time_s": 0.1, "pixel": [3, 5]}])
        self.assertEqual([p["pixel"] for p in fill(a, b)["samples"]], [[1, 2], [3, 5]])
        cases = variants(a, b)
        self.assertEqual(cases["add"], {0: [1, 2], 1: [3, 5]})
        self.assertEqual(cases["reselect"], {0: [8, 2]})
        self.assertEqual(cases["drop"], {0: [1, 2]})
        with self.assertRaises(ValueError):
            fill(a, dict(b, video_sha256="b"))
        with self.assertRaises(ValueError):
            mean(a, dict(b, frame_times_s=[0.0, 0.2]))

    def test_guard(self):
        base = {"id": "clip", "duration_s": 40, "video_sha256": "sha", "remove_s": [[2, 5]]}
        alt = dict(base, remove_s=[[7, 14], [18, 24], [30, 33]])
        self.assertTrue(use_motion(100, 49))
        self.assertEqual(cautious(base, alt, (100, 49), [], "padded"), base)
        guarded = cautious(base, alt, (100, 80), [17], "padded")
        self.assertEqual(guarded["remove_s"], [[2, 5], [8, 13]])
        self.assertEqual(guarded["keep_s"], [[0, 2], [5, 8], [13, 40]])

    def test_old_prefill_is_available(self):
        proposal = {"xy": [4, 4], "source": "bridge"}
        old = {"proposal": proposal, "options": [proposal]}
        self.assertIs(prefill(old, None), old)
        new = prefill(old, [20, 20])
        self.assertEqual(old["proposal"], new["options"][1])
        self.assertEqual(old["proposal"]["xy"], [4, 4])
