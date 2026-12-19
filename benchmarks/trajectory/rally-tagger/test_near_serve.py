import unittest

import numpy as np

from near_serve import extend, project


class NearServeTests(unittest.TestCase):
    def setUp(self):
        clock = np.arange(101) / 50
        # Camera looks down court. The near baseline is five metres away.
        cam = {
            "position_m": [-5, 5.485, 2],
            "world_to_camera": [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
            "focal_px": [500, 500],
            "principal_px": [500, 500],
            "image_size_px": [1000, 1000],
        }
        source = {"id": "a", "video_sha256": "sha"}
        self.track = dict(source, camera=cam, frame_times_s=clock.tolist())
        self.prior = dict(source, hits_s=[])
        body = [[500, 570, 0.9] for _ in range(17)]
        body[9] = [500, 500, 0.95]
        person = {
            "x_m": 0,
            "visible": True,
            "edge_clipped": False,
            "box_xyxy_px": [450, 480, 550, 700],
            "keypoints": body,
        }
        self.pose = dict(source, timestamps_s=[1.4], frames=[{"near": [person]}])
        self.cache = {"video_sha256": "sha", "blobs": []}
        self.weak = {"video_sha256": "sha", "weak": []}
        for t in clock:
            dt = t - 1.4
            # Weak parabolic toss, three missing exposures, strong receding flight.
            y = 3.4 - 4.905 * (t - 1) ** 2
            self.weak["weak"].append(
                [[500, 500 - 100 * (y - 2), 0.24]] if 0.4 <= t < 1.37 else []
            )
            z = dt / (1 + 5 * dt) if dt > 0 else 0
            pix = [500 - 600 * z, 500 - 100 * (1.4 - 4.905 * 0.4**2 - 6 * z), 3.0]
            self.cache["blobs"].append([pix] if dt > 0.035 else [])

    def calls(self):
        return extend(self.track, self.prior, [self.cache, self.weak], self.pose)[
            "hits_s"
        ]

    def test_recover_with_outage(self):
        calls = self.calls()
        self.assertEqual(len(calls), 1)
        self.assertAlmostEqual(calls[0], 1.4, delta=0.04)
        self.assertEqual(self.prior["hits_s"], [])

    def test_existing_rally_or_close_hit(self):
        for old in ([0.53], [1.5]):
            self.prior["hits_s"] = old
            self.assertEqual(self.calls(), old)

    def test_no_pose(self):
        self.pose["frames"][0]["near"] = []
        self.assertEqual(self.calls(), [])

    def test_unhit_toss(self):
        self.cache["blobs"] = [[] for _ in self.cache["blobs"]]
        self.assertEqual(self.calls(), [])

    def test_validate_sources(self):
        self.weak["weak"].pop()
        with self.assertRaises(ValueError):
            self.calls()
        self.pose["id"] = "b"
        with self.assertRaisesRegex(ValueError, "Mismatched source"):
            self.calls()

    def test_project_other_end(self):
        cam = self.track["camera"]
        cam.update(
            position_m=[28.77, 5.485, 2],
            world_to_camera=[[0, 1, 0], [0, 0, -1], [-1, 0, 0]],
        )
        xy = project(self.track, [self.weak], None)
        np.testing.assert_allclose(xy[xy[:, 0] == 1, 1:3], [[0, 3.4]])
