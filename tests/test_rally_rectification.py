import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from benchmarks.trajectory.physlift.hybrid.rectify_rally import lens_filter, rectify
from snufspin.calibration import Calibration, Camera, CourtMapping, Intrinsics, read_calibration
from snufspin.video import probe_video
from test_court_calibration import camera_fixture


class RallyRectificationTests(unittest.TestCase):
    def test_rejects_unsupported_calibration(self):
        lens = camera_fixture(distortion=[-.1, .01, 0, 0]).intrinsics
        with self.assertRaisesRegex(ValueError, "single radial"):
            lens_filter(lens, 1280, 720)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_rectified_pixels_match_pinhole_and_preserve_timing(self):
        K = [[240, 0, 160], [0, 240, 120], [0, 0, 1]]
        lens = Intrinsics(K, [-.25, 0, 0, 0])
        pose = camera_fixture()
        camera = Camera(lens, pose.R, pose.t)
        expected = np.array([280., 200.])
        xy = lens.distort(expected)[0]
        frame = np.zeros((240, 320, 3), np.uint8)
        cv2.circle(frame, tuple(np.rint(xy).astype(int)), 3, (255, 255, 255), -1)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "distorted.mp4"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", "bgr24",
                "-video_size", "320x240", "-framerate", "30000/1001", "-i", "-",
                "-vf", "select=not(eq(n\\,2))", "-fps_mode", "passthrough",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source),
            ], input=frame.tobytes() * 5, check=True)
            original = probe_video(source)
            cal = Calibration(CourtMapping.from_camera(camera), {"method": "fixture"}, camera)
            (folder / "distorted.json").write_text(json.dumps(cal.to_report(original)))
            rectify(folder)
            target = probe_video(folder / "clip.mp4")
            report = json.loads((folder / "camera.json").read_text())
            result = read_calibration(target, report)
            self.assertIsNone(result.camera.intrinsics.distortion)
            np.testing.assert_allclose(result.camera.intrinsics.K, K)
            np.testing.assert_allclose(result.camera.center, camera.center)
            np.testing.assert_allclose(target.timestamps_s, original.timestamps_s, atol=1e-5)
            cap = cv2.VideoCapture(str(target.path))
            ok, image = cap.read()
            cap.release()
            self.assertTrue(ok)
            spot = np.argwhere(image[:, :, 0] > 128).mean(0)[::-1]
            np.testing.assert_allclose(spot, expected, atol=1)
