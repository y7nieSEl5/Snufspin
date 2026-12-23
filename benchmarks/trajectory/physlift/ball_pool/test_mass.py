import sys
import unittest
from pathlib import Path

import numpy as np

from rescan import components
from tile_mass import additions


class TestMass(unittest.TestCase):
    def setUp(self):
        self.hm = np.zeros((288, 512), np.float32)
        self.hm[10, 10] = 0.75
        self.hm[11, 11] = 0.875
        self.hm[11, 12] = 0.5
        self.hm[10, 30] = 0.95
        self.box = (0, 0, 512, 288)
        self.blobs, self.labels = components(self.hm, self.box)

    def test_weighted(self):
        # Strict threshold, diagonal connectivity, a strong and a weak component.
        self.assertEqual(len(self.blobs), 2)
        x, y, mass = self.blobs[0]
        self.assertAlmostEqual(mass, 1.625)
        self.assertAlmostEqual(x, 10 + 0.875 / mass)
        self.assertEqual(x, y)
        self.assertLess(self.blobs[1][2], 1)
        self.assertEqual(self.labels[11, 12], 0)
        self.assertEqual(components(None, self.box), ([], None))
        self.assertEqual(components(np.zeros_like(self.hm), self.box)[0], [])

    def test_upstream(self):
        src = Path.home() / "Projects/snufspin-tracker-benchmark/upstream/wasb/src"
        if not src.is_dir():
            self.skipTest("WASB checkout unavailable")
        from omegaconf import OmegaConf

        sys.path.insert(0, str(src))
        try:
            from detectors.postprocessor import TracknetV2Postprocessor
        finally:
            sys.path.pop(0)
        cfg = {
            k: OmegaConf.load(src / f"configs/{k}/{file}.yaml")
            for k, file in (
                ("detector", "tracknetv2"),
                ("model", "wasb"),
                ("dataloader", "default"),
            )
        }
        pp = TracknetV2Postprocessor(cfg)
        for hm in [self.hm, np.zeros_like(self.hm), np.ones_like(self.hm) * 0.7]:
            coords, scores = pp._detect_blob_concomp(hm)
            expected = [[*xy, p] for xy, p in zip(coords, scores)]
            np.testing.assert_allclose(components(hm, self.box)[0], expected, rtol=1e-6)

    def test_separate_scores(self):
        data = dict(
            components={"4": {"1": {"0": self.blobs}}},
            records={
                "4": {"1": {"0": [[11, 11, 0.875], [30, 10, 0.95], [41, 10, 0.2]]}}
            },
            memberships={"4": {"1": {"0": [1, 2, 0]}}},
        )
        self.assertEqual(additions(data, "4", "1", [0], []), self.blobs)
        self.assertEqual(additions(data, "4", "1", [0], [[12, 11, 2]]), self.blobs[1:])
        diag = additions(data, "4", "1", [0], [], 0.15)
        self.assertEqual(
            diag, [[30, 10, self.blobs[1][2]], [11, 11, 1.625], [41, 10, 0.2]]
        )
        args = (data, "4", "1", [0], [])
        self.assertEqual(
            additions(*args, 0.5, raw_scores=True), [[30, 10, 0.95], [11, 11, 0.875]]
        )
        self.assertEqual(additions(*args, 0.5), diag[:2])
        with self.assertRaises(ValueError):
            additions({"records": {}}, "4", "1", [0], [])


if __name__ == "__main__":
    unittest.main()
