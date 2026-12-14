"""Label independence, temporal support and retention invariants."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from activity_data import observations, training_masks
from activity_decode import decode, protect_motion
from activity_model import (
    EVENTS,
    LIVE,
    STATES,
    Activity,
    features,
    losses,
    propose,
    segments,
    targets,
)
from activity_pose import motion_times
from activity_stereo import flight_windows


def example():
    clock = np.arange(0, 20, 0.05).tolist()
    track = {
        "id": "court",
        "video_sha256": "video",
        "frame_times_s": clock,
        "camera": {
            "principal_px": [0, 0],
            "focal_px": [500, 500],
            "world_to_camera": np.eye(3).tolist(),
        },
        "samples": [{"time_s": t, "pixel": [100 * t, 10]} for t in clock if t < 6],
    }
    frame = {
        "id": "court",
        "frame_times_s": clock,
        "classes": list(EVENTS),
        "probabilities": np.zeros((len(clock), 3)).tolist(),
    }
    return track, frame


class SequenceTest(unittest.TestCase):
    def test_features_do_not_consume_truth_or_pose(self):
        row, frame = example()
        frame["probabilities"][300][0] = 0.91
        x, end = features(row, frame)
        self.assertEqual(end, 20)
        self.assertAlmostEqual(x[150, 9], 0.91)
        self.assertEqual(x[150, 0], 0)
        row.update(events=[{"kind": "hit", "time_s": 0.1}], states=[[0, "idle"]])
        for s in row["samples"]:
            s.update(phase="dead", clean=False, players={"unexpected": 1})
        np.testing.assert_array_equal(x, features(row, frame)[0])
        with self.assertRaises(ValueError):
            features(row, dict(frame, id="other"))
        with self.assertRaises(ValueError):
            features(row, dict(frame, frame_times_s=np.array(frame["frame_times_s"]) + 0.2))

    def test_sequences_and_coarse_targets(self):
        y, _ = targets(
            {
                "states": [[0, "serve"], [0.2, "rally"], [0.4, "delayed_return"], [0.5, "loose"]],
                "events": [],
            },
            7,
        )
        self.assertEqual(list(y >= LIVE), [True] * 5 + [False] * 2)
        self.assertEqual(segments(y, 0.67)[-1], [0.5, 0.67, "loose"])
        r = {
            "recording": "02_27_2026",
            "events": [],
            "coverage_s": {"hit": [[0.1, 0.4]]},
            "downtime_s": [[0, 0.2]],
        }
        y, _ = targets(r, 5, True)
        self.assertEqual(list(y), [-1, 8, 9, 9, -1])
        with self.assertRaises(ValueError):
            targets(dict(r, recording="held-out"), 5, True)

    def test_marginal_loss_ignores_padding(self):
        y = torch.tensor([[8, 9, -1]])
        z = torch.zeros((1, 3, 3))
        output = torch.zeros((1, 3, len(STATES) + 3), requires_grad=True)
        a, b = losses(output, y, z)
        self.assertAlmostEqual(float(a.detach()), -0.5 * np.log(5 * 3 / 64), places=6)
        (a + b).backward()
        self.assertEqual(float(output.grad[0, -1].abs().sum()), 0)
        model = Activity().eval()
        data = torch.randn(1, 70, 12)
        before = model(data[:, :53], torch.ones(1, 53))
        after = model(data, torch.arange(70)[None, :] < 53)
        torch.testing.assert_close(before, after[:, :53])

    def test_visibility_replay_is_split_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "data"
            p.write_text(json.dumps({"recording": "held-out"}) + "\n")
            with self.assertRaises(ValueError):
                training_masks(p)
        row, _ = example()
        r = observations(
            dict(row, states=[[0, "idle"]], events=[], duration_s=20, fps=20),
            [(np.array([0, 1]), np.array([True, False]))],
            np.random.default_rng(1),
        )
        self.assertEqual(set(r), {"id", "camera", "frame_times_s", "samples"})
        self.assertEqual(len(r["frame_times_s"]), 400)

    def test_retention_guards(self):
        row, frame = example()
        p = {
            "id": "court",
            "duration_s": 20.0,
            "observations": 100,
            "video_sha256": "video",
            "live": [0.0] * 200,
        }
        hits = {"id": "court", "hits": [{"time_s": 2}, {"time_s": 18}]}
        cuts = propose(p, hits, [])
        self.assertEqual(cuts["remove_s"], [[4.5, 15.5]])
        self.assertEqual(propose(dict(p, observations=0), hits, [])["remove_s"], [])
        self.assertEqual(propose(p, hits, [[7, 8]])["remove_s"], [])
        quiet = {"id": "court", "video_sha256": "video", "stalled_s": [], "remove_s": []}
        other = dict(row, samples=[])
        self.assertEqual(decode(row, frame, hits, cuts, quiet, "guarded", other)["remove_s"], [])
        self.assertTrue(decode(row, frame, hits, cuts, quiet, "guarded", row)["remove_s"])
        self.assertIs(protect_motion(cuts, None), cuts)
        cue = {"id": "court", "video_sha256": "video", "motion_s": [9.0]}
        self.assertEqual(protect_motion(cuts, cue)["remove_s"], [])
        with self.assertRaises(ValueError):
            protect_motion(cuts, dict(cue, id="other"))

    def test_pose_only_provides_positive_evidence(self):
        def player(u, confidence):
            k = np.tile([0.0, 0.0, 1.0], (17, 1))
            k[9] = [u, 0.0, confidence]
            return {
                "track_id": "far-1",
                "visible": True,
                "box_xyxy_px": [0, 0, 70, 100],
                "keypoints": k,
            }

        def cues(conf):
            return motion_times(
                {
                    "timestamps_s": [0, 0.1],
                    "frames": [{"near": [], "far": [player(u, conf)]} for u in [0.0, 40.0]],
                }
            )

        self.assertEqual(cues(1), [0.1])
        self.assertEqual(cues(0.1), [])

    def test_stereo_partial_labels_require_motion_and_agreement(self):
        t = np.arange(0, 1, 1 / 60)
        xyz = np.column_stack((15 * t, t + 5, t + 1))
        self.assertTrue(flight_windows((t, xyz, 0 * t)))
        self.assertFalse(flight_windows((t, xyz, 1 + t)))
        self.assertFalse(flight_windows((t, xyz * 0 + 1, 0 * t)))
