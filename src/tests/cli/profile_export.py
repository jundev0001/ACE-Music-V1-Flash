"""`acemusic profile --save` with the bundled reference report: no service and no models.

Run after `cargo build`:
    python src/tests/cli/profile_export.py

A fresh benchmark writes through the same code; src/tests/cli/profile.py covers that path with
a running service.
"""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
BINARY = ROOT / "target/debug" / ("acemusic.exe" if os.name == "nt" else "acemusic")


class ProfileSave(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)
        # The reference is read offline; nothing listens at this address.
        self.env = dict(os.environ, ACEMUSIC_HOST="http://127.0.0.1:9", NO_COLOR="1")

    def profile(self, *args):
        return subprocess.run(
            [str(BINARY), "profile", *args],
            cwd=self.folder,
            env=self.env,
            capture_output=True,
            timeout=30,
        )

    def test_save_writes_exactly_what_json_prints(self):
        (self.folder / "report.json").write_text("an earlier report")
        # A bare file name is relative to the working folder.
        result = self.profile("--show", "reference", "--json", "--save", "report.json")
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertEqual((self.folder / "report.json").read_bytes(), result.stdout)
        self.assertEqual(json.loads(result.stdout)["id"], "reference")

    def test_save_beside_markdown_while_the_table_is_printed(self):
        result = self.profile("--show", "reference", "-o", "report.md", "--save", "report.json")
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        # stdout keeps the table; the files hold the complete report.
        self.assertIn(b"Workbench", result.stdout)
        with self.assertRaises(json.JSONDecodeError):
            json.loads(result.stdout)
        printed = self.profile("--show", "reference", "--json")
        self.assertEqual((self.folder / "report.json").read_bytes(), printed.stdout)
        markdown = (self.folder / "report.md").read_text(encoding="utf-8")
        self.assertTrue(markdown.startswith("# ACE Music"), markdown[:40])
        # The temporary file was renamed into place, not left beside it.
        self.assertEqual(sorted(path.name for path in self.folder.iterdir()), ["report.json", "report.md"])

    def test_save_refuses_list_and_names_a_file_it_cannot_write(self):
        refused = self.profile("--list", "--save", "report.json")
        self.assertEqual(refused.returncode, 2)
        self.assertIn(b"--save", refused.stderr)
        missing = self.profile("--show", "reference", "--save", "missing/report.json")
        self.assertEqual(missing.returncode, 1)
        self.assertIn(b"Cannot write missing/report.json", missing.stderr)
        # The failure comes before the summary, and leaves nothing behind.
        self.assertEqual(missing.stdout, b"")
        self.assertEqual(list(self.folder.iterdir()), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
