import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from annotate import Session, blind_batch
from september import KEYS, VERSION, draft_marks, prepare, score


class SeptemberTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        test = self.root / "test"
        test.mkdir()
        self.records = {}
        for key in KEYS:
            video = key.encode()
            (test / f"{key}.mp4").write_bytes(video)
            times = [i / 10 for i in range(40)]
            meta = {
                "id": key,
                "video_sha256": key,
                "times": times,
                "proxy_sha256": hashlib.sha256(video).hexdigest(),
            }
            (test / f"{key}.json").write_text(json.dumps(meta))
            row = {
                "id": key,
                "video_sha256": key,
                "duration_s": 4.0,
                "hits_s": [1.0],
                "remove_s": [[3.0, 4.0]],
            }
            self.records[key] = {
                "arms": {"original": {**row, "hits_s": []}, "rev50": row},
                "proxy_sha256": meta["proxy_sha256"],
                "marks": draft_marks(times, [1.0], [0.0] * 40),
            }
        self.frozen = self.root / "frozen.json"
        self.frozen.write_text(json.dumps({"version": VERSION, "clips": self.records}))

    def test_incomplete_and_wrong_protocol(self):
        with self.assertRaisesRegex(ValueError, "Finish all"):
            score(self.root)
        assisted = self.root / "assisted"
        self.assertFalse((assisted / "marks.jsonl").exists())
        clips, _ = blind_batch(self.root / "test")
        with self.assertRaisesRegex(ValueError, "review mode"):
            Session(assisted, clips)
        self.frozen.write_text(self.frozen.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "prediction file"):
            prepare(self.root)

    def test_preserve_edits_and_score_actual_calls(self):
        session, _, _ = prepare(self.root)
        for key in KEYS:
            item = session.state["clips"][key]
            item["done"] = True
            self.assertEqual(
                [m["kind"] for m in item["marks"]], ["dead", "live", "hit", "dead"]
            )
        session.state["clips"]["t1"]["marks"].pop(2)
        session.save(session.state)
        result = score(self.root)
        self.assertEqual(result["review"], "model-assisted")
        current = result["arms"]["rev50"]["total"]
        self.assertEqual(current["hits"], 2)
        self.assertEqual(current["calls"], 3)
        self.assertEqual(current["f1_100"], 0.8)
        self.assertEqual(current["removed_dead_s"], 3.0)
        self.assertEqual(result["arms"]["original"]["total"]["matched_100"], 0)
        for line in (session.directory / "marks.jsonl").read_text().splitlines():
            self.assertEqual(
                json.loads(line)["assisted"],
                hashlib.sha256(self.frozen.read_bytes()).hexdigest(),
            )

    def test_clock_bounds(self):
        with self.assertRaisesRegex(ValueError, "Hit outside"):
            draft_marks([0.0, 0.1, 0.2], [0.05], [1.0, 1.0, 1.0])
        self.assertEqual(
            draft_marks([0.0, 0.1], [], [0.0, 0.0]), [{"kind": "dead", "frame": 0}]
        )
