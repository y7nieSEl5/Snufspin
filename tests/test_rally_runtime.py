import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from snufspin.rally.runner import verify
from snufspin.wasb import source_digest


class RallyRuntimeTests(unittest.TestCase):
    def test_package_without_git_or_benchmarks(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(__file__).resolve().parents[1] / "snufspin"
            shutil.copytree(package, Path(tmp) / "snufspin",
                            ignore=shutil.ignore_patterns("__pycache__"))
            env = dict(os.environ, PYTHONPATH="", PATH="")
            for args in (["-m", "snufspin", "analyze-rally", "--help"],
                         ["-c", "import snufspin.rally_pipeline"]):
                subprocess.run([sys.executable, *args], cwd=tmp, env=env,
                               check=True, stdout=subprocess.PIPE)
            result = subprocess.run(
                [sys.executable, "-m", "snufspin", "analyze-rally", __file__, "--output", tmp],
                cwd=tmp, env=env, capture_output=True, text=True)
            self.assertIn("Run directory already exists", result.stderr)
            self.assertEqual(result.returncode, 1)

    def test_replay_calibration_and_hand_flags(self):
        from snufspin.rally import runner

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            root = Path(tmp).resolve()
            parser = argparse.ArgumentParser()
            runner.add_command(parser.add_subparsers())
            for radial in (False, True):
                work = root / ("radial" if radial else "pinhole")
                args = parser.parse_args(["analyze-rally", __file__, "--output", str(work),
                                          "--near-hand", "left", *(["--radial"] if radial else [])])
                with (patch.object(runner, "ROOT", root), patch.object(runner, "verify"),
                      patch.object(Path, "resolve", lambda p, **kw: p),
                      patch.object(subprocess, "run") as invoke):
                    runner.run(args)
                calls = [call.args[0][2:] for call in invoke.call_args_list]
                calibration = calls[1]
                self.assertEqual(calibration[:2], ["snufspin", "calibrate-court"])
                self.assertEqual(calibration[2], calls[0][-1])
                self.assertNotIn("--solver", calibration)
                self.assertEqual("--radial" in calibration, radial)
                geo = calibration[calibration.index("--geocalib-weights") + 1]
                self.assertEqual(geo.name, "distorted.tar" if radial else "pinhole.tar")
                if radial:
                    self.assertEqual(calls[2], ["snufspin.rally.rectify_rally", work / "raw/match"])
                self.assertEqual(calls[-3][1], "capture")
                self.assertEqual(calls[-1][-2:], ["--near-hand", "left"])

    def test_manifest_rejects_changed_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest"
            manifest.write_text(hashlib.sha256(b"original").hexdigest() + "  weights\n")
            weights = root / "weights"
            weights.write_bytes(b"original")
            verify(root, manifest)
            weights.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                verify(root, manifest)

    def test_source_digest_covers_names_and_contents(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            module = root / "module.py"
            module.write_text("x = 1")
            original = source_digest(root)
            (root / "__pycache__").mkdir()
            (root / "__pycache__/module.pyc").touch()
            self.assertEqual(original, source_digest(root))
            module.write_text("x = 2")
            self.assertNotEqual(original, source_digest(root))
            module.write_text("x = 1")
            module.rename(root / "other.py")
            self.assertNotEqual(original, source_digest(root))
