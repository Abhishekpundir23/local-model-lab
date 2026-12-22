"""No model, credentials, third-party dependencies or network access required."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).parent / "guest8"), *sys.path]):
    import build_batch


class PackageTests(unittest.TestCase):
    def test_reproducible_allowlist_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.pyz"
            second = Path(tmp) / "second.pyz"
            self.assertEqual(build_batch.build(first), build_batch.build(second))
            with self.assertRaises(FileExistsError):
                build_batch.build(first)
            with zipfile.ZipFile(first) as bundle:
                self.assertIsNone(bundle.testzip())
                self.assertEqual(set(bundle.namelist()), set(build_batch.FILES) |
                                 {"__main__.py", "experiments/__init__.py", "experiments/guest8/__init__.py"})
                for path in build_batch.FILES:
                    self.assertEqual(bundle.read(path), (build_batch.ROOT / path).read_bytes())

    @unittest.skipUnless(sys.platform.startswith("linux") and os.uname().machine == "x86_64",
                         "Linux x64 only")
    def test_isolated_zipapp_uses_bundled_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "batch.pyz"
            build_batch.build(archive)
            cache = root / "cache"
            cache.mkdir()
            run = subprocess.run([sys.executable, "-I", "-B", archive, "--cache", cache,
                                  "--two-slots", "--json-lines"], input=b'["Example"]', capture_output=True,
                                 timeout=10, cwd=root)
            self.assertEqual(run.returncode, 1)
            self.assertFalse(run.stdout)
            self.assertIn(b"Offline mode needs", run.stderr)
            self.assertIn(b"Qwen3.5-2B-Q4_K_M.gguf", run.stderr)
            self.assertNotIn(b"Example", run.stderr)
            self.assertEqual([p.name for p in cache.iterdir()], [".setup.lock"])
