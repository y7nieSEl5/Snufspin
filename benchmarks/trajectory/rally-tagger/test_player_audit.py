import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from player_audit import audit


class PlayerAuditTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        clip = self.root / "example"
        clip.mkdir()
        header = dict(video_sha256="video", calibration_sha256="camera", mode="singles")
        times = [0., .5, 1.]
        row = dict(near=[dict(visible=True, edge_clipped=True)], far=[dict(visible=False)])
        players = dict(**header, timestamps_s=times, frames=[row] * 3)
        (clip / "players.json").write_text(json.dumps(players))
        context = dict(**header, samples=[
            dict(frame=frame, time_s=times[frame], near=[dict(wrist_proximity=value)],
                 far=[dict(wrist_proximity=None)]) for frame, value in [(0, .4), (1, .5)]
        ])
        (clip / "context.json").write_text(json.dumps(context))
        self.review = dict(example=dict(video_sha256="video", frames=[0, 2], hit_frames=[0, 2],
                                        events=[dict(kind="hit", frame=0), dict(kind="net", frame=1),
                                                dict(kind="hit", frame=2)]))

    def test_keeps_missing_ball_contacts_in_denominator(self):
        summary = audit(self.review, self.root, [])
        self.assertEqual(summary["marked_hits"], 2)
        self.assertEqual(summary["hits_without_measurement"], 1)
        self.assertEqual(summary["hits_at_or_below_max_net"], 1)
        self.assertEqual(summary["clips"]["example"]["near"]["hits_without_unclipped_player"], 2)

    def test_rejects_incompatible_review(self):
        self.review["example"]["video_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "Unaligned"):
            audit(self.review, self.root, [])
