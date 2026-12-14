import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from joint_eval import evaluate
from joint_frames import INPUTS, Joint, encode, example, loss, sampler, with_mass
from stereo_replay import estimate
from test_activity import example as fixture
from wasb_replay import profile, replay


class TestJoint(unittest.TestCase):
    def test_no_label_inputs(self):
        row, _ = fixture()
        x, end = encode(row)
        self.assertEqual(x.shape, (1200, INPUTS))
        self.assertEqual(end, 20)
        row.update(events=[], states=[[0, "idle"]], fps=20)
        for s in row["samples"]:
            s.update(clean=True, phase="dead", players={"pose": 1})
        np.testing.assert_array_equal(x, encode(row)[0])
        net = Joint()
        batch = example(row, row)[None]
        self.assertTrue(torch.isfinite(loss(net, batch, True)))
        self.assertTrue(torch.isfinite(loss(net, batch, False)))

    def test_padding(self):
        batch = sampler([torch.ones(6, INPUTS + 5)], "cpu")(2)
        self.assertTrue((batch[:, 6:, :INPUTS] == 0).all())
        self.assertTrue((batch[:, 6:, INPUTS:] == -1).all())

    def test_replay(self):
        row, _ = fixture()
        row["camera"]["image_size_px"] = [1000, 500]
        row["samples"] = row["samples"][:2]
        blocks = [[[0.0, 0.01, -0.01, 3.0], [0.05, 0.0, 0.0, 0.0]]]
        out = replay(row, blocks, np.random.default_rng(1))
        self.assertEqual(out["samples"], [{"time_s": 0.0, "pixel": [10.0, 5.0], "mass": 3.0}])
        self.assertEqual(len(row["samples"]), 2)
        with self.assertRaises(ValueError):
            profile([{"id": "game3-clip1"}], None, None)

    def test_source_and_prefix(self):
        row, _ = fixture()
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d) / "cache"
            source = Path(d) / "track"
            cache.write_text(
                json.dumps({"video_sha256": "video", "blobs": [[[0.0, 10.0, 3.0]]] * 401})
            )
            source.write_text(
                json.dumps({"video_sha256": "video", "timestamps_s": row["frame_times_s"] + [20.0]})
            )
            with self.assertRaises(ValueError):
                with_mass(row, cache)
            out = with_mass(row, cache, source=source)
            self.assertEqual(out["samples"][0]["mass"], 3.0)
            self.assertEqual(out["samples"][1]["mass"], 0.0)

    def test_stereo_omits_center(self):
        t = np.arange(-8, 9) / 60
        p = np.column_stack([10 + 20 * t, 4 + t, 1.0 - 5 * t * t])
        p[8] = 500
        np.testing.assert_allclose(estimate((t, p, np.zeros_like(t)), 0.0), [10, 4, 1])
        self.assertIsNone(estimate((t, p, np.zeros_like(t)), 0.13))

    def test_masked_review(self):
        r, f = fixture()
        f["probabilities"][20][0] = 0.98
        f["probabilities"][40][0] = 0.8
        labels = {"hits_s": [1.0, 2.0], "unknown_s": [[0.8, 1.2]], "approx_s": []}
        s = evaluate({"k": f}, {"k": labels}, {"k": r})
        self.assertEqual([s["matched"], s["total"], s["calls"], s["ap"]], [1, 1, 1, 1.0])
