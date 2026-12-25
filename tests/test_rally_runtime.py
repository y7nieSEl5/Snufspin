import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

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
