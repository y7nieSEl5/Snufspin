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

    def test_refined_prefill_keeps_combined_baseline(self):
        path = self.root / "frozen.json"
        data = json.loads(path.read_text())
        row = data["u1"]
        row.update(
            toss=[], multi=[], combined=[{"time_s": 0.3}], refined=[{"time_s": 0.7}]
        )
        path.write_text(json.dumps(data))
        session, _, frozen = prepare(self.root)
        draft = session.state["clips"]["u1"]
        self.assertEqual(draft["marks"], [{"kind": "hit", "frame": 7}])
        draft["done"] = True
        report = evaluate(session, frozen)
        self.assertEqual(report["prefill"], "refined")
        self.assertEqual(report["pooled"]["combined"]["matched"], 0)
        self.assertEqual(report["pooled"]["refined"]["matched"], 1)

    def test_competitive_prefill_keeps_frozen_rescan(self):
        path = self.root / "frozen.json"
        data = json.loads(path.read_text())
        data["u1"].update(
            toss=[], multi=[], combined=[], refined=[],
            rescan=[{"time_s": 0.3}], competitive=[{"time_s": 0.6}],
        )
        path.write_text(json.dumps(data))
        session, _, frozen = prepare(self.root)
        draft = session.state["clips"]["u1"]
        self.assertEqual(draft["marks"], [{"kind": "hit", "frame": 6}])
        draft["done"] = True
        result = evaluate(session, frozen)
        self.assertEqual(result["prefill"], "competitive")
        self.assertEqual(result["pooled"]["rescan"]["matched"], 0)
        self.assertEqual(result["pooled"]["competitive"]["matched"], 1)

    def test_flight_prefill_keeps_prior_calls_for_scoring(self):
        path = self.root / "frozen.json"
        data = json.loads(path.read_text())
        row = data["u1"]
        row.update(
            toss=[], multi=[], combined=[], refined=[], rescan=[],
            competitive=[{"time_s": 0.2}], near_serve=[{"time_s": 0.4}],
            flights=[{"time_s": 0.8}],
        )
        path.write_text(json.dumps(data))
        session, _, frozen = prepare(self.root)
        draft = session.state["clips"]["u1"]
        self.assertEqual(draft["marks"], [{"kind": "hit", "frame": 8}])
        draft["done"] = True
        result = evaluate(session, frozen)
        self.assertEqual(result["prefill"], "flights")
        self.assertEqual(result["pooled"]["competitive"]["matched"], 0)
        self.assertEqual(result["pooled"]["near_serve"]["matched"], 0)
        self.assertEqual(result["pooled"]["flights"]["matched"], 1)

    def test_ownership_prefill_keeps_flight_control(self):
        path = self.root / "frozen.json"
        data = json.loads(path.read_text())
        row = data["u1"]
        row.update(
            toss=[], multi=[], combined=[], refined=[], rescan=[], competitive=[],
            near_serve=[], flights=[{"time_s": 0.2}], ownership=[{"time_s": 0.7}],
        )
        path.write_text(json.dumps(data))
        session, _, frozen = prepare(self.root)
        draft = session.state["clips"]["u1"]
        self.assertEqual(draft["marks"], [{"kind": "hit", "frame": 7}])
        draft["done"] = True
        result = evaluate(session, frozen)
        self.assertEqual(result["prefill"], "ownership")
        self.assertEqual(result["pooled"]["flights"]["matched"], 0)
        self.assertEqual(result["pooled"]["ownership"]["matched"], 1)

    def test_partial_flight_comparison_rejected(self):
        path = self.root / "frozen.json"
        data = json.loads(path.read_text())
        data["u1"].update(
            toss=[], multi=[], combined=[], refined=[], rescan=[], competitive=[],
        )
        for key in ("near_serve", "flights", "ownership"):
            data["u1"][key] = []
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Incomplete flight comparison"):
                prepare(self.root)
            del data["u1"][key]

    def test_partial_competitive_comparison_rejected(self):
        path = self.root / "frozen.json"
        for name in ("rescan", "competitive"):
            data = {"u1": {name: []}}
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Incomplete competitive comparison"):
                prepare(self.root)

    def test_incomplete_refinement_rejected(self):
        path = self.root / "frozen.json"
        data = json.loads(path.read_text())
        data["u1"]["refined"] = []
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Incomplete refinement"):
            prepare(self.root)

    def test_exclusions_apply_to_every_arm_without_editing_marks(self):
        folder = self.root / "preview"
        path = self.root / "frozen.json"
        data = json.loads(path.read_text())
        info = json.loads((folder / "u1.json").read_text())
        (folder / "u2.json").write_text(
            json.dumps(dict(info, id="u2", video_sha256="second"))
        )
        (folder / "u2.mp4").write_bytes(b"test")
        data["u2"] = dict(data["u1"], id="u2", video_sha256="second")
        path.write_text(json.dumps(data))
        s, _, f = prepare(self.root)
        for draft in s.state["clips"].values():
            draft["done"] = True
        s.save(s.state)
        original = s.path.read_bytes()
        rule = self.root / "review-exclusions.json"
        config = {
            "prediction_sha256": s.assistance["u2"],
            "clips": {"u2": "Timing uncertain"},
        }
        rule.write_text(json.dumps(config))
        report = evaluate(s, f)
        self.assertEqual(report["excluded_clips"], config["clips"])
        self.assertEqual(list(report["clips"]), ["u1"])
        for counts in report["pooled"].values():
            self.assertEqual(
                (counts["marks"], counts["calls"], counts["matched"]), (1, 1, 1)
            )
        self.assertEqual(s.path.read_bytes(), original)
        for bad in (
            dict(config, prediction_sha256="wrong"),
            dict(config, clips={"u3": "unknown"}),
            dict(config, clips={"u1": "", "u2": ""}),
        ):
            rule.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                evaluate(s, f)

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
