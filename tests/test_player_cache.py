import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from snufspin.calibration import Calibration, CourtMapping
from snufspin.pipeline import Shot, analyze, load_or_track_players
from snufspin.video import Video


class PlayerCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        video_path = root / "source.mp4"
        video_path.write_bytes(b"video")
        self.video = Video(video_path, 1280, 720, (0., .1, .2))
        self.calibration = root / "calibration.json"
        self.write_calibration()
        self.cache = root / "results" / "players.json"

    def write_calibration(self):
        cal = Calibration(CourtMapping([[0, 20, 100], [-20, 0, 650], [0, 0, 1]]), {})
        self.calibration.write_text(json.dumps(cal.to_report(self.video)))

    def load(self, **kwargs):
        return load_or_track_players(self.video, self.calibration, cache=self.cache, **kwargs)

    @patch("snufspin.pose.PoseDetector")
    def test_reuses_matching_cache_and_refreshes_on_changes(self, detector):
        detector.return_value.source = {"model": "fixture"}
        detector.return_value.frames.side_effect = lambda *args: [[]] * 3
        first = self.load()
        detector.assert_called_once()
        cached = self.load()
        detector.assert_called_once()
        self.assertEqual(cached, json.loads(json.dumps(first)))

        updated = self.load(mode="custom", slot_counts={"near": 1, "far": 2})
        self.assertEqual(updated["slot_counts"], {"near": 1, "far": 2})
        self.assertEqual(detector.call_count, 2)

        self.calibration.write_text(self.calibration.read_text() + "\n")
        changed_cal = self.load(mode="custom", slot_counts={"near": 1, "far": 2})
        self.assertNotEqual(updated["calibration_sha256"], changed_cal["calibration_sha256"])
        self.assertEqual(detector.call_count, 3)

        self.video.path.write_bytes(b"new video")
        self.write_calibration()
        changed_video = self.load(mode="custom", slot_counts={"near": 1, "far": 2})
        self.assertNotEqual(first["video_sha256"], changed_video["video_sha256"])
        self.assertEqual(detector.call_count, 4)

        changed_model_input = self.load(mode="custom", slot_counts={"near": 1, "far": 2}, image_size=960)
        self.assertEqual(changed_model_input["tracking_config"]["image_size"], 960)
        self.assertEqual(detector.call_count, 5)

        self.cache.write_text("{invalid")
        self.load()
        self.assertEqual(detector.call_count, 6)

    def test_analyze_exposes_aligned_player_frames_to_shot_consumer(self):
        frames = tuple(dict(frame=i) for i in range(3))
        seen = []

        def classify(inputs):
            seen.extend(inputs.player_frames)

        analyze(self.video, (), (Shot(1, 2),), player_frames=frames, classify=classify)
        self.assertEqual(seen, list(frames[1:]))
        with self.assertRaisesRegex(ValueError, "player frames"):
            analyze(self.video, (), (Shot(1, 2),), player_frames=frames[1:])
