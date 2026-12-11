import json
import tempfile
import unittest
from pathlib import Path

from physics import prepare, report
from pilot import reviewed_labels
from score import match_pairs, read_rows, score


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def rows(self, name, *records):
        path = self.root / name
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        return path

    def test_matching_keeps_original_indices_and_maximizes_count_first(self):
        self.assertEqual(match_pairs([1.1, 1.0], [1.01, 0.92], 0.1), ((1, 1), (0, 0)))
        self.assertEqual(len(match_pairs([1., 1.05], [1.], 0.1)), 1)
        self.assertEqual(match_pairs([1.], [0.95, 1.01], 0.1), ((0, 1),))

    def test_quiet_intervals_use_disjoint_half_open_timestamps(self):
        frames = dict(frames=[2, 3], quiet_frames=[[0, 1], [4, 5]], hit_frames=[2])
        marks = reviewed_labels("a", frames, list(range(7)))
        ref = self.rows("marks.jsonl", marks)
        self.rows("events.jsonl", dict(id="a", hits=[dict(id=str(i), time_s=i) for i in [0, 2, 4, 6]]))
        result = score(ref, self.root)
        self.assertEqual(result["within_100ms"]["precision"], 1.)
        self.assertEqual(result["quiet"]["seconds"], 4.)
        self.assertEqual(result["quiet"]["calls"], 2)
        self.assertEqual(result["combined_100ms"]["precision"], 1 / 3)
        with self.assertRaises(ValueError):
            reviewed_labels("a", dict(frames, quiet_frames=[[1, 2]]), list(range(7)))

    def test_live_and_downtime_majorities_are_per_interval_and_by_elapsed_time(self):
        ref = self.rows("marks.jsonl", dict(id="a", interval_s=[1, 11], complete=True,
                                            downtime_s=[[3, 4], [4, 7], [9, 11]], hits_s=[7.5]))
        # Union is [0, 5) and [7.5, 12). The first shot starts before review.
        hits = [dict(id="x", time_s=0), dict(id="y", time_s=2), dict(id="z", time_s=7.5)]
        self.rows("events.jsonl", dict(id="a", hits=hits))
        self.rows("shots.jsonl", *[dict(id=i, input=dict(duration_s=d))
                                   for i, d in [("x", 4), ("y", 3), ("z", 4.5)]])
        report = score(ref, self.root)
        result = report["shot_window_agreement"]
        self.assertEqual(result["live"]["majority_intervals"], 2)
        self.assertEqual(result["live"]["fraction"], 3.5 / 4)
        self.assertEqual(result["downtime"]["intervals"], 2)
        self.assertEqual(result["downtime"]["majority_intervals"], 0)  # ties do not win
        self.assertEqual(result["downtime"]["fraction"], 2 / 6)
        self.assertEqual(report["within_100ms"]["calls"], 2)
        self.assertEqual(report["within_100ms"]["matched"], 1)

    def test_no_shots_and_no_labeled_play(self):
        ref = self.rows("marks.jsonl", dict(id="a", interval_s=[0, 6], complete=True,
                                            downtime_s=[[0, 6]], hits_s=[]))
        self.rows("events.jsonl", dict(id="a", hits=[]))
        self.rows("shots.jsonl")
        result = score(ref, self.root)["shot_window_agreement"]
        self.assertIsNone(result["live"]["fraction"])
        self.assertEqual(result["downtime"]["majority_intervals"], 1)
        self.assertEqual(result["downtime"]["fraction"], 1.)
        self.rows("events.jsonl", dict(id="a", hits=[dict(id="x", time_s=1)]))
        with self.assertRaisesRegex(ValueError, "shot window"):
            score(ref, self.root)
        self.rows("shots.jsonl", dict(id="x", input=dict(duration_s=-1)))
        with self.assertRaisesRegex(ValueError, "shot window"):
            score(ref, self.root)

    def test_reference_and_oracle_eligibility_are_separate(self):
        events = [dict(time_s=i, kind=k, position_m=[1., 2., 0.033])
                  for i, k in enumerate(["hit", "hit", "bounce", "bounce", "hit", "net", "bounce"])]
        samples = [dict(time_s=i, clean=i != 1.5, phase="incoming_to_far",
                        pixel=[100., 200.], onset_offset_s=None) for i in [1., 1.5, 1.8, 3.]]
        ref = self.rows("test.jsonl", dict(rally_id=1, events=events, samples=samples, camera={}))
        self.rows("events.jsonl", dict(id=1, hits=[dict(id=str(i), time_s=i) for i in [1, 4]]))
        result = score(ref, self.root)
        self.assertEqual(result["unobserved_hits"], 3)
        self.assertEqual(result["within_100ms"]["recall"], 2 / 3)
        prepare(ref, self.root)
        raw, clean = read_rows(self.root / "oracle-shots.jsonl")
        self.assertEqual(len(raw["input"]["detections"]), 3)
        self.assertEqual(len(clean["input"]["detections"]), 2)
        self.assertEqual(set(clean["input"]["detections"][0]), {"pixel", "time_s"})
        self.rows("physics.jsonl", dict(id="1", landing_m=[4., 6., 0.]), dict(id="4", landing_m=None))
        self.rows("oracle-physics.jsonl", dict(id="bounds/1", landing_m=None),
                  dict(id="clean/1", landing_m=[1., 2., 0.]))
        result = report(self.root)
        self.assertEqual(result["matched_with_reference_landing"], 1)
        self.assertEqual(result["available"]["predicted"]["median_m"], 5.)
        self.assertEqual(result["paired"]["predicted"]["count"], 0)
        self.assertEqual(result["predicted_vs_clean"]["predicted"]["count"], 1)

    def test_dead_only_calls_count_toward_precision(self):
        ref = self.rows("test.jsonl", dict(rally_id=1, events=[], samples=[]),
                        dict(rally_id=2, events=[dict(kind="hit", time_s=0.)], samples=[]))
        self.rows("events.jsonl", dict(id=1, hits=[dict(id="a", time_s=1.)]),
                  dict(id=2, hits=[dict(id="b", time_s=0.)]))
        result = score(ref, self.root)
        self.assertEqual(result["dead_only"], dict(clips=1, calls=1, clips_with_calls=1))
        self.assertEqual(result["within_100ms"]["precision"], 0.5)
