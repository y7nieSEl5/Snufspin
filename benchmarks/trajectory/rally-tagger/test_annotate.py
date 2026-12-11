import json
from pathlib import Path
import tempfile
import unittest

from annotate import Session, byte_range, review
from score import score


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.clip = dict(times=[0., 0.04, 0.08, 0.12, 0.16], video_sha256="test")
        self.session = Session(self.root, {"mar4": self.clip})
        self.draft = dict(done=False, marks=[dict(frame=0, kind="dead"), dict(frame=2, kind="live"),
                                             dict(frame=2, kind="hit", side="Near", uncertain=True),
                                             dict(frame=4, kind="dead")])
        self.state = dict(self.session.state, clips={"mar4": self.draft})

    def test_autosave_reload_conflict_and_export_gate(self):
        self.session.save(self.state)
        second = Session(self.root, self.session.clips)
        self.assertEqual(second.state["clips"]["mar4"], self.draft)
        with self.assertRaises(FileExistsError):
            second.save(self.state)
        with self.assertRaises(ValueError):
            second.save(second.state, export=True)
        self.assertFalse((self.root / "marks.jsonl").exists())

    def test_complete_clip_matches_across_boundary_and_counts_downtime_once(self):
        self.draft["done"] = True
        self.session.save(self.state, export=True)
        data = json.loads((self.root / "reviewed.json").read_text())["mar4"]
        self.assertEqual(data["downtime_frames"], [[0, 1], [4, 4]])
        self.assertEqual(data["hit_frames"], [2])
        self.assertTrue(data["events"][0]["uncertain"])
        calls = [dict(id="serve", time_s=0.07), dict(id="extra", time_s=0.19)]
        (self.root / "events.jsonl").write_text(json.dumps(dict(id="mar4", hits=calls)))
        result = score(self.root / "marks.jsonl", self.root)
        self.assertEqual(result["within_100ms"]["precision"], 0.5)
        self.assertEqual(result["downtime_100ms"]["false_calls"], 1)
        self.assertAlmostEqual(result["downtime_100ms"]["seconds"], 0.12)

    def test_finish_requires_initial_label_and_live_hits(self):
        self.draft["done"] = True
        for i in (0, 1):
            marks = self.draft["marks"].copy()
            marks.pop(i)
            with self.assertRaises(ValueError):
                review("mar4", dict(done=True, marks=marks), self.clip)

    def test_browser_ranges(self):
        self.assertEqual(byte_range("bytes=0-1", 10), (0, 2))
        self.assertEqual(byte_range("bytes=5-", 10), (5, 10))
        self.assertEqual(byte_range("bytes=-2", 10), (8, 10))
        with self.assertRaises(ValueError):
            byte_range("bytes=10-", 10)
