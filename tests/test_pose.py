import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from snufspin.pose import PoseDetector, _predict_batches


class PoseTests(unittest.TestCase):
    def test_detector_preserves_empty_frames_and_partial_batches(self):
        sizes = []

        def field(data):
            return SimpleNamespace(data=SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: data)))

        def predict(batch):
            sizes.append(len(batch))
            return [SimpleNamespace(boxes=field(np.array([[i, 3, 6, 8, .8, 0]] * (i % 2))),
                                    keypoints=field(np.ones((i % 2, 17, 3)))) for i in batch]

        frames = list(_predict_batches(range(1, 6), predict, 2))
        self.assertEqual(sizes, [2, 2, 1])
        self.assertEqual([len(row) for row in frames], [1, 0, 1, 0, 1])
        self.assertEqual(frames[-1][0].box, [5, 3, 6, 8])
        self.assertEqual(len(frames[-1][0].keypoints), 17)
        with self.assertRaisesRegex(ValueError, "lost frames"):
            list(_predict_batches([1], lambda batch: [], 1))

    def test_validate_checkpoint_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            path.write_bytes(b"wrong model")
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                PoseDetector(path, "cpu", 640, 1)
