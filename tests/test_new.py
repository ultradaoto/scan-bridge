"""`scan_bridge new`: which projects the pipeline would run."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from helpers import make_project

from scan_bridge.cli import main


class NewTest(unittest.TestCase):
    def test_dry_run_lists_fused_projects_and_skips_previews(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "projects"
            make_project(root, "Project_20261301090000", [("sA", "fused"), ("sB", "fused")])
            make_project(root, "Project_20261301091500", [("sC", "fused")])
            make_project(root, "Project_20261301093000", [("sD", "preview")])
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main(["new", "--projects-dir", str(root), "--dry-run"])
            text = buf.getvalue()
            self.assertEqual(code, 0)
            self.assertIn("2 project(s) to run", text)
            self.assertIn("Project_20261301090000", text)
            self.assertIn("Project_20261301091500", text)
            self.assertIn("Project_20261301093000  skipped: no fused scan", text)


if __name__ == "__main__":
    unittest.main()
