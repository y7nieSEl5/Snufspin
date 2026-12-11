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

    def test_zoom_restores_source_pixels_and_rejects_artificial_edges(self):
        from snufspin.pose import Pose, merge_views

        video = SimpleNamespace(width=800, height=600)
        original = Pose([120, 120, 159, 200], .8, [[140, 160, .8]] * 17)
        zoom = Pose([20, 21, 60, 100], .9, [[40, 60, .95]] * 17)
        clipped = Pose([0, 5, 10, 190], .99, [[0, 0, 0]] * 17)
        merged = merge_views([original], [clipped, zoom], [100, 100, 500, 300], video)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].box, [120, 121, 160, 200])
        self.assertEqual(merged[0].keypoints[9], [140, 160, .95])
        self.assertEqual(merge_views([], [clipped], [0, 0, 400, 300], video), [clipped])

    def test_crop_cannot_replace_a_full_player_with_a_torso(self):
        from snufspin.pose import Pose, merge_views

        video = SimpleNamespace(width=1920, height=1088)
        original = Pose([510, 360, 720, 910], .90, [[600, 500, .9]] * 17)
        torso = Pose([110, 160, 320, 329], .95, [[200, 250, .9]] * 15 + [[0, 0, 0]] * 2)
        crop = [400, 200, 1520, 534]
        self.assertEqual(merge_views([original], [torso], crop, video), [original])
