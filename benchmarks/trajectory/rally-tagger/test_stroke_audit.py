import unittest

from stroke_audit import AUDIT, evaluate


class StrokeAuditTest(unittest.TestCase):
    def setUp(self):
        labels = [
            ("near forehand", "near forehand", "missed"),
            ("far forehand", "far backhand", "far forehand"),
            ("near backhand", "far backhand", "abstained"),
            ("near backhand", "abstained", "near forehand"),
            ("far forehand", "missed", "missed"),
            ("no hit", "near forehand", "abstained"),
        ]
        self.selected = [
            ({"clip": "t1", "index": i, "prediction": pred}, {"rules": rules})
            for i, (_, pred, rules) in enumerate(labels)
        ]
        self.export = {
            "id": AUDIT,
            "complete": True,
            "hands": {"t1": {"near": "left", "far": "unsure"}},
            "rows": [{**self.selected[i][0], "answer": label[0]} for i, label in enumerate(labels)],
        }

    def test_outcomes(self):
        result = evaluate(self.export, self.selected, {("t1", "near"): "left"})
        self.assertEqual(
            result["network"]["all"],
            {
                "total": 5,
                "correct": 1,
                "missed": 1,
                "wrong_stroke": 1,
                "abstained": 1,
                "wrong_player": 1,
            },
        )
        self.assertEqual(result["rules"]["all"]["missed"], 2)
        self.assertEqual(result["network"]["far"]["total"], 2)
        self.assertEqual(result["excluded"], {"no hit": 1})
        self.assertEqual(len(result["hand_checks"]), 1)
        self.assertEqual(result["hand_checks"][0]["prediction"], "left")

    def test_frozen_rows(self):
        for field, value in (("prediction", "abstained"), ("index", 4), ("answer", None)):
            rows = [{**self.export["rows"][0], field: value}, *self.export["rows"][1:]]
            with self.assertRaises(ValueError):
                evaluate({**self.export, "rows": rows}, self.selected, {})
        for change in ({"complete": False}, {"id": "other"}, {"rows": self.export["rows"][:-1]}):
            with self.assertRaises(ValueError):
                evaluate({**self.export, **change}, self.selected, {})
