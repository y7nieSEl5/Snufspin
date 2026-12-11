from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from player_session import continuity, prepare_player_session
from snufspin.video import Video


class PlayerSessionTests(unittest.TestCase):
    def setUp(self):
        self.times = (0., .02, .04, .7)

        def person(x, source="ankles"):
            return dict(track_id="near-1", visible=True, x_m=x, y_m=2.,
                        position_source=source, box_xyxy_px=[20, 20, 100, 120])

        absent = dict(track_id="far-1", visible=False)
        self.frames = [dict(frame=i, near=[person(x, src)], far=[absent])
                       for i, (x, src) in enumerate([(3., "ankles"), (3.2, "ankles"),
                                                      (4.8, "hips"), (7., "hips")])]
        self.report = dict(schema_version=2, width=120, height=120, frames=self.frames,
                           timestamps_s=self.times)

    def test_continuity_flags_jump_and_ignores_gap(self):
        result = continuity(self.report)
        first = result["tracks"][0]
        self.assertEqual(first["close_steps"], 2)
        self.assertEqual(first["depth_flags"], 1)
        self.assertEqual(first["image_flags"], 0)
        self.assertEqual(first["hip_frames"], 2)
        self.assertEqual([f["frame"] for f in result["flags"]], [2])

    @patch("player_session.probe_video")
    def test_matching_hashes_and_playback_clock(self, probe):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            for name in ("source", "copy", "calibration"):
                (p / name).write_text(name)
            self.report.update(video_sha256=sha256(b"source").hexdigest(),
                               calibration_sha256=sha256(b"calibration").hexdigest())
            (p / "players.json").write_text(json.dumps(self.report))
            entry = dict(video="source", playback="copy", players="players.json",
                         calibration="calibration", title="Fixture",
                         playback_sha256=sha256(b"copy").hexdigest())
            manifest = p / "manifest.json"
            manifest.write_text(json.dumps(dict(clip=entry)))
            probe.return_value = Video(p / "copy", 120, 120, self.times, .016683)
            metadata, video, data = prepare_player_session(manifest)
            self.assertEqual(metadata["clips"]["clip"]["title"], "Fixture")
            self.assertEqual(metadata["clips"]["clip"]["first_pts_s"], .016683)
            self.assertEqual(video["clip"], p / "copy")
            self.assertEqual(json.loads(data["clip"])["frames"], self.frames)
            probe.return_value = Video(p / "copy", 120, 120, (0., .03, .04, .7))
            with self.assertRaisesRegex(ValueError, "frame metadata"):
                prepare_player_session(manifest)
            (p / "copy").write_text("wrong")
            with self.assertRaisesRegex(ValueError, "playback copy hash"):
                prepare_player_session(manifest)
