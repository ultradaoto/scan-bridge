"""Milestone 2: a merge started from the mirrored case-back pose is refused before it runs."""

import json
import tempfile
import unittest
from pathlib import Path

from helpers import GOOD_POSE, MIRRORED_POSE, REAL_PROJECTS, make_project

from scan_bridge.cli import main
from scan_bridge.merge import load_pose
from scan_bridge.projects import read_project


@unittest.skipUnless(MIRRORED_POSE.is_file(), "scans/case_back_2026-11-09 not on this machine")
class MirroredPoseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.out = self.root / "out"

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_file_is_a_mirror(self):
        import numpy as np
        self.assertLess(np.linalg.det(load_pose(MIRRORED_POSE)[:3, :3]), 0)
        if GOOD_POSE.is_file():
            self.assertGreater(np.linalg.det(load_pose(GOOD_POSE)[:3, :3]), 0)

    def check_refused(self, code):
        self.assertEqual(code, 2)
        gate = json.loads((self.out / "gate.json").read_text())
        self.assertFalse(gate["pass"])
        self.assertEqual(gate["verdict"], "fail")
        self.assertTrue(gate["refused_before_merge"])
        self.assertTrue(any("mirror" in r and "det" in r for r in gate["reasons"]), gate["reasons"])
        self.assertLess(gate["start_pose_det"], 0)
        # refused before staging: nothing was copied and stitch_scans never ran
        self.assertFalse((self.out / "inputs").exists())
        self.assertFalse((self.out / "run.log").exists())
        self.assertFalse((self.out / "transforms.json").exists())

    def test_refused_on_a_two_scan_project(self):
        make_project(self.root / "projects", "Project_20261109164832", [("sIn", "fused"), ("sOut", "fused")])
        code = main(["merge", "164832", "--projects-dir", str(self.root / "projects"),
                     "--start-pose", str(MIRRORED_POSE), "--out", str(self.out)])
        self.check_refused(code)

    @unittest.skipUnless((REAL_PROJECTS / "Project_20261109164832").is_dir(), "case-back project not on this machine")
    def test_refused_on_the_real_case_back_project(self):
        project = read_project(REAL_PROJECTS / "Project_20261109164832")
        before = {s.fused: s.fused.stat().st_mtime_ns for s in project.fused_sessions}
        code = main(["merge", str(project.dir), "--start-pose", str(MIRRORED_POSE), "--out", str(self.out)])
        self.check_refused(code)
        self.assertEqual(before, {s.fused: s.fused.stat().st_mtime_ns for s in project.fused_sessions})

    @unittest.skipUnless(GOOD_POSE.is_file(), "corrected pose not on this machine")
    def test_right_handed_pose_gets_past_the_check(self):
        make_project(self.root / "projects", "Project_20261109164832", [("sIn", "fused"), ("sOut", "fused")])
        code = main(["merge", "164832", "--projects-dir", str(self.root / "projects"),
                     "--start-pose", str(GOOD_POSE), "--out", str(self.out), "--dry-run"])
        self.assertEqual(code, 0)
        self.assertFalse((self.out / "gate.json").exists())
        self.assertTrue((self.out / "inputs" / "start_pose.npy").is_file())


class PreflightTest(unittest.TestCase):
    def test_single_scan_project_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            make_project(root / "projects", "Project_20261109171102", [("sF", "fused")])
            code = main(["merge", "171102", "--projects-dir", str(root / "projects"), "--out", str(root / "out")])
            self.assertEqual(code, 2)
            gate = json.loads((root / "out" / "gate.json").read_text())
            self.assertIn("needs at least two", gate["reasons"][0])

    def test_preview_only_project_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            make_project(root / "projects", "Project_20261109163828", [("sD", "preview"), ("sE", "preview")])
            code = main(["merge", "163828", "--projects-dir", str(root / "projects"), "--out", str(root / "out")])
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
