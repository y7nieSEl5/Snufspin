import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from review import prepare, score, suggestions


class TestReview(unittest.TestCase):
    def test_union_and_export(self):
        times = [i / 100 for i in range(100)]
        a, b = [0.1, 0.5], [0.16, 0.8]
        self.assertEqual(suggestions(a, b, times), [13, 50, 80])
        self.assertEqual(suggestions(b, a, times), [13, 50, 80])
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "review").mkdir()
            (root / "sealed").mkdir()
            (root / "review/f1.mp4").write_bytes(b"review-media")
            sha = hashlib.sha256(b"review-media").hexdigest()
            (root / "review/f1.json").write_text(
                json.dumps(
                    {
                        "id": "f1",
                        "times": times,
                        "source_sha256": "source",
                        "video_sha256": "video",
                        "proxy_sha256": sha,
                    }
                )
            )
            (root / "plan.json").write_text(json.dumps({"f1": {"sha256": "source"}}))
            pred = root / "sealed/predictions.json"
            pred.write_text(
                json.dumps(
                    {"f1": {"video_sha256": "video", "hybrid": a, "live_play": b}}
                )
            )
            (root / "sealed/predictions.sha256").write_text(
                hashlib.sha256(pred.read_bytes()).hexdigest()
            )
            session, _, results = prepare(root)
            with self.assertRaises(ValueError):
                score(session, results)
            marks = session.state["clips"]["f1"]
            marks["marks"][-1]["uncertain"] = True
            marks["done"] = True
            session.save(session.state)
            session.save(session.state, export=True)
            session, _, results = prepare(root)
            report = score(session, results)
            self.assertEqual(report["pooled"]["hybrid"]["matched"], 2)
            self.assertEqual(report["pooled"]["live_play"]["matched"], 1)
            self.assertEqual(report["pooled"]["live_play"]["extra"], 0)
            self.assertEqual(report["clips"]["f1"]["paired_hits"]["hybrid_only"], 1)
            pred.write_text("{}")
            with self.assertRaises(ValueError):
                prepare(root)


if __name__ == "__main__":
    unittest.main()
