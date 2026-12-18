import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from unseen_review import MODES, evaluate, prepare


class UnseenTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        folder = self.root / "preview"
        folder.mkdir()
        proxy = folder / "u1.mp4"
        proxy.write_bytes(b"test")
        info = {
            "id": "u1",
            "video_sha256": "video",
            "source_sha256": "source",
            "proxy_sha256": hashlib.sha256(proxy.read_bytes()).hexdigest(),
        }
        proxy.with_suffix(".json").write_text(
            json.dumps(dict(info, times=[i / 10 for i in range(10)]))
        )
        (self.root / "frozen.json").write_text(
            json.dumps(
                {"u1": dict(info, **{name: [{"time_s": 0.2}] for name in MODES})}
            )
        )

    def test_corrections_survive_reload_and_export(self):
        s, _, f = prepare(self.root)
        with self.assertRaises(ValueError):
            evaluate(s, f)
        draft = s.state["clips"]["u1"]
        self.assertEqual(draft["marks"], [{"kind": "hit", "frame": 2}])
        draft["marks"] = [
            {"kind": "hit", "frame": 3},
            {"kind": "hit", "frame": 6},
            {"kind": "hit", "frame": 9, "uncertain": True},
        ]
        draft["done"] = True
        s.save(s.state)
        reload, _, f = prepare(self.root)
        self.assertEqual(reload.state["clips"]["u1"], draft)
        result = evaluate(reload, f)["pooled"]["sequence"]
        self.assertEqual(
            [
                result[k]
                for k in (
                    "matched",
                    "marks",
                    "matched50",
                    "unchanged_frame",
                    "excluded_marks",
                )
            ],
            [1, 2, 0, 0, 1],
        )
        reload.save(reload.state, export=True)
        self.assertEqual(
            json.loads((reload.directory / "marks.jsonl").read_text())["scope"],
            ["hits"],
        )

    def test_recovery_prefill_and_paired_scoring(self):
        path = self.root / "frozen.json"
        data = json.loads(path.read_text())
        row = data["u1"]
        row.update(toss=[], multi=[], combined=[{"time_s": 0.6}])
        path.write_text(json.dumps(data))
        session, _, frozen = prepare(self.root)
        draft = session.state["clips"]["u1"]
        self.assertEqual(draft["marks"], [{"kind": "hit", "frame": 6}])
        draft["done"] = True
        report = evaluate(session, frozen)
        self.assertEqual(report["prefill"], "combined")
        self.assertEqual(report["pooled"]["sequence"]["matched"], 0)
        self.assertEqual(report["pooled"]["combined"]["matched"], 1)

    def test_partial_recovery_rejected(self):
        path = self.root / "frozen.json"
        data = json.loads(path.read_text())
        data["u1"]["combined"] = []
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Incomplete recovery"):
            prepare(self.root)

    def test_wrong_source_or_prediction_file(self):
        prepare(self.root)
        path = self.root / "frozen.json"
        path.write_text(path.read_text() + "\n")
        with self.assertRaises(ValueError):
            prepare(self.root)
        (self.root / "preview/u1.mp4").write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            prepare(self.root)

    def test_reject_state_edits(self):
        s, _, _ = prepare(self.root)
        s.state["clips"]["u1"]["marks"].append({"kind": "dead", "frame": 0})
        with self.assertRaises(ValueError):
            s.save(s.state)
