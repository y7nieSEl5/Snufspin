import unittest

import numpy as np

from motion_eval import adjacent
from shot_attributes import classify, receive
from shot_flights import assess, windows
from stroke_motion import evidence, profiles, racket_support, stroke
from volley import features, intervals


def sample():
    ts = [i / 30 for i in range(31)]
    source = {"id": "court", "video_sha256": "source"}
    camera = {
        "position_m": [-4, 0, 0],
        "world_to_camera": np.eye(3).tolist(),
        "focal_px": [100, 100],
        "principal_px": [0, 0],
    }
    track = dict(
        source,
        camera=camera,
        frame_times_s=ts,
        samples=[{"time_s": t, "pixel": [135, 100]} for t in ts],
    )
    calls = dict(source, hits=[{"time_s": 0.1}, {"time_s": 0.6}])
    frames = []
    for t in ts:
        points = np.zeros((17, 3))
        points[[5, 6, 11, 12]] = [100, 100, 1]
        points[9] = [80, 100, 1]
        points[10] = [135, 100 + 130 * (t - 0.6), 1]
        player = {
            "keypoints": points.tolist(),
            "visible": True,
            "box_xyxy_px": [50, 50, 150, 150],
            "edge_clipped": False,
            "track_id": "near-1",
        }
        frames.append({"near": [player], "far": []})
    return track, calls, dict(source, timestamps_s=ts, frames=frames)


def fitted(window):
    return {
        "id": window["id"],
        "method": "two_arc_ode",
        "refined_bounce_s": 0.2,
        "spin": {"status": "class_only", "class": "slice"},
        "samples": [
            {"time_s": d["time_s"], "position_m": [-2.65, 1, 1]}
            for d in window["input"]["detections"]
        ],
    }


class StrokeTests(unittest.TestCase):
    def test_player_and_manual_hand(self):
        track, calls, pose = sample()
        for hand, expected in [("left", "backhand"), ("right", "forehand")]:
            result = classify(track, calls, pose, hands={"near-1": hand})["shots"][-1]
            self.assertEqual((result["stroke"], result["hand_source"]), (expected, "provided"))
        self.assertIsNone(classify(track, calls, pose)["shots"][-1]["stroke"])
        with self.assertRaises(ValueError):
            classify(track, calls, pose, hands={"other": "left"})

    def test_camera_reversal(self):
        track, _, pose = sample()
        item = evidence(track, pose, [0.6])[0]
        self.assertEqual(
            (item["side"], item["contact_side"], item["hand_vote"]), ("near", "right", "right")
        )
        track["camera"]["position_m"][0] = 30
        self.assertEqual(stroke(evidence(track, pose, [0.6])[0], "right"), "backhand")
        for f in pose["frames"]:
            for p in f["near"][0]["keypoints"]:
                p[0] = 200 - p[0]
        for s in track["samples"]:
            s["pixel"][0] = 65
        other = evidence(track, pose, [0.6])[0]
        self.assertEqual((other["side"], stroke(other, "right")), ("far", "forehand"))

    def test_inference_abstains(self):
        left = {"track_id": "a", "hand_vote": "left"}
        right = {"track_id": "a", "hand_vote": "right"}
        self.assertEqual(profiles([left] * 3)[0], {})
        self.assertEqual(profiles([left] * 4 + [right, None])[0], {"a": "left"})
        self.assertEqual(profiles([left] * 4 + [right] * 2)[0], {})
        self.assertIsNone(stroke({"contact_side": None}, "right"))

    def test_ambiguous_player_and_occlusion(self):
        track, _, pose = sample()
        base = [(0.6, 0.35)]
        self.assertEqual(racket_support(base, track, None), base)
        self.assertGreater(racket_support(base, track, pose)[0][1], 0.35)
        for f in pose["frames"]:
            f["far"] = [dict(f["near"][0], track_id="far-1")]
        self.assertEqual(racket_support(base, track, pose), base)
        for f in pose["frames"]:
            f["far"] = []
            f["near"][0]["visible"] = False
        self.assertIsNone(evidence(track, pose, [0.6])[0])

    def test_wrong_sources(self):
        track, calls, pose = sample()
        with self.assertRaises(ValueError):
            classify(track, dict(calls, id="other"))
        with self.assertRaises(ValueError):
            classify(track, calls, dict(pose, video_sha256="other"))
        pose["timestamps_s"] = list(pose["timestamps_s"])
        pose["timestamps_s"][1] += 0.01
        with self.assertRaises(ValueError):
            classify(track, calls, pose)
        with self.assertRaises(ValueError):
            classify(track, calls, signal={}, model=None)
        with self.assertRaises(ValueError):
            classify(
                track, calls, signal={"id": "court", "frame_times_s": [], "classes": []}, model={}
            )

    def test_no_pose_preserves_calls(self):
        track, calls, _ = sample()
        out = classify(track, calls)["shots"]
        self.assertEqual([s["time_s"] for s in out], [0.1, 0.6])
        self.assertTrue(all(s["stroke"] is s["receive"] is s["spin"] is None for s in out))

    def test_adjacent_excludes_intervening_call_and_pause(self):
        r = {
            "truth": [0.1, 0.6, 1.2, 1.6],
            "live_s": [[0, 1], [1.1, 2]],
            "hits": [(t, 1) for t in [0.1, 0.3, 0.6, 1.2, 1.6]],
        }
        self.assertEqual(adjacent([r], "hits"), {"adjacent": 1, "within_live": 2, "median_ms": 0})


class FlightTests(unittest.TestCase):
    def test_incoming_and_outgoing(self):
        track, calls, _ = sample()
        a, b = windows(track, calls)
        self.assertLess(a["input"]["duration_s"], 0.5)
        fits = {a["id"]: fitted(a), b["id"]: dict(fitted(b), method="unresolved")}
        one, two = classify(track, calls, fits=fits)["shots"]
        self.assertTrue(one["slice_candidate"])
        self.assertEqual(one["spin"], "backspin")
        self.assertIsNone(one["receive"])
        self.assertEqual(two["receive"], "after_bounce")
        self.assertAlmostEqual(two["evidence"]["incoming_bounce_s"], 0.3)
        self.assertIsNone(two["spin"])
        track["samples"][5]["pixel"][0] += 1
        with self.assertRaises(ValueError):
            classify(track, calls, fits=fits)

    def test_quality_gates(self):
        track, calls, _ = sample()
        w = next(windows(track, calls))
        fit = fitted(w)
        fit["spin"]["status"] = "unresolved"
        self.assertIsNone(assess(w, fit)["spin"])
        fit["samples"][0]["position_m"][0] += 2
        self.assertIsNone(assess(w, fit)["bounce_s"])
        with self.assertRaises(ValueError):
            assess(w, dict(fit, id="old"))
        self.assertEqual(list(windows(dict(track, samples=[]), calls)), [None, None])

    def test_volley_needs_continuous_evidence(self):
        a, b = {"side": "far"}, {"side": "near"}
        good = {"airborne": True, "crossed": True, "last_s": 0.66}
        self.assertEqual(receive(None, None, good, 0.99, 0.7), "volley")
        for f in [{}, dict(good, crossed=False), dict(good, last_s=0.2), dict(good, bounce_s=0.4)]:
            self.assertIsNone(receive(a, b, f, 0.99, 0.7))
        self.assertIsNone(receive(a, a, good, 0.99, 0.7))
        self.assertIsNone(receive(a, b, good, 0.1, 0.7))
        self.assertIsNone(receive(a, b, good, 0.99, 3.1))

    def test_airborne_path(self):
        track, calls, _ = sample()
        w = next(windows(track, calls))
        fit = dict(fitted(w), method="one_arc_spline", reason="no_bounce_detected")
        for i, (d, s) in enumerate(zip(w["input"]["detections"], fit["samples"])):
            s["position_m"][0] = 8 + i * 0.5
            d["pixel"][0] = (12 + i * 0.5) * 100
        self.assertEqual(receive(None, None, assess(w, fit), 0.9, 0.5), "volley")
        del fit["samples"][1:6]
        self.assertFalse(assess(w, fit)["airborne"])

    def test_synthetic_targets(self):
        row = {
            "events": [
                {"kind": k, "time_s": i / 2}
                for i, k in enumerate(["hit", "hit", "bounce", "hit", "net", "hit", "hit"])
            ],
            "states": [[2.6, "waiting"]],
        }
        self.assertEqual(list(intervals(row)), [(0, 0.5, 1), (0.5, 1.5, 0)])
        track, _, _ = sample()
        s = {"probabilities": [[0, 0, 0]] * 31}
        self.assertEqual(features(track, s, 0, 1).shape, (12,))
        self.assertIsNone(features(dict(track, samples=track["samples"][:10]), s, 0, 1))
