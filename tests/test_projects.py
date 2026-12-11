import tempfile
import unittest
from pathlib import Path

from helpers import REAL_PROJECTS, make_project

from scan_bridge.obp import parse_obp
from scan_bridge.projects import find_project, format_listing, read_ply_header, scan_projects


class ObpTest(unittest.TestCase):
    def test_creality_layout(self):
        text = ("name: project\r\ndata_dir: pQSBv_5VhE_4adr_zhwk\r\ncombinations:\r\n  []\r\nsessions:\r\n"
                "  - slTylDh_DJhLOn_6mmn49_sbcuP2\r\n  - sTy6WA3_5QEpfQ_7vDkcc_jgySTN\r\nplatform: windows\r\n")
        d = parse_obp(text)
        self.assertEqual(d["data_dir"], "pQSBv_5VhE_4adr_zhwk")
        self.assertEqual(d["sessions"], ["slTylDh_DJhLOn_6mmn49_sbcuP2", "sTy6WA3_5QEpfQ_7vDkcc_jgySTN"])
        self.assertEqual(d["combinations"], [])
        self.assertEqual(d["platform"], "windows")
        self.assertNotIn("_unparsed", d)

    def test_inline_list_and_unknown_lines(self):
        d = parse_obp("sessions: [a, 'b']\ncombinations:\n  - group: 1\n    members: [a, b]\n")
        self.assertEqual(d["sessions"], ["a", "b"])
        self.assertIn("_unparsed", d)        # a nested mapping is kept aside, not fatal


class ProjectsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        make_project(root, "Project_20261109145213", [("sA", "fused"), ("sB", "fused"), ("sC", "fused")], crlf=True)
        make_project(root, "Project_20261109163828", [("sD", "preview"), ("sE", "preview")])
        make_project(root, "Project_20261109171102", [("sF", "fused")])
        make_project(root, "Project_20261109180000", [("sG", "fused"), ("sH", "missing")])
        self.root = root

    def tearDown(self):
        self.tmp.cleanup()

    def test_sessions_in_obp_order_and_flags(self):
        projects = {p.name: p for p in scan_projects(self.root)}
        self.assertEqual(len(projects), 4)
        lid = projects["Project_20261109145213"]
        self.assertEqual([s.id for s in lid.sessions], ["sA", "sB", "sC"])
        self.assertEqual([s.index for s in lid.fused_sessions], [1, 2, 3])
        self.assertTrue(lid.fused_sessions[0].fused_header.has_normals)
        self.assertEqual(lid.fused_sessions[0].fused_header.faces, 1)
        self.assertFalse(lid.no_fused)

        preview = projects["Project_20261109163828"]
        self.assertTrue(preview.preview_only)
        self.assertEqual([s.kind for s in preview.sessions], ["preview", "preview"])
        self.assertEqual(preview.sessions[0].model_header.faces, 0)

        self.assertEqual(len(projects["Project_20261109171102"].fused_sessions), 1)
        self.assertEqual([s.kind for s in projects["Project_20261109180000"].sessions], ["fused", "missing"])

    def test_listing_flags_preview_only(self):
        text = format_listing(scan_projects(self.root), self.root)
        self.assertIn("Project_20261109163828", text)
        self.assertIn("NO Fused.ply: preview point clouds only", text)
        self.assertIn("1 without Fused.ply (cannot be merged): Project_20261109163828", text)
        self.assertIn("one fused scan: merge cleans and closes it alone", text)

    def test_find_project_by_tail(self):
        self.assertEqual(find_project("145213", self.root).name, "Project_20261109145213")
        self.assertEqual(find_project("Project_20261109171102", self.root).name, "Project_20261109171102")
        with self.assertRaises(LookupError):
            find_project("2026110914", self.root)      # no name ends with it
        make_project(self.root, "Project_20261109190000", [("sX", "fused")])
        with self.assertRaises(LookupError):
            find_project("0000", self.root)            # 180000 and 190000: ambiguous

    def test_renamed_project(self):
        make_project(self.root, "Project_20261210155456-fullclosecalc-v2", [("sA", "fused"), ("sB", "preview")])
        for spec in ("155456", "fullclosecalc-v2", "Project_20261210155456-fullclosecalc-v2"):
            self.assertEqual(find_project(spec, self.root).name, "Project_20261210155456-fullclosecalc-v2")
        p = find_project("155456", self.root)
        self.assertEqual(p.created.isoformat(), "2026-12-10T15:54:56")
        self.assertIn("Project_20261210155456-fullclosecalc-v2  2026-12-10 15:54",
                      format_listing(scan_projects(self.root), self.root))

    def test_nothing_is_written(self):
        before = sorted((p, p.stat().st_mtime_ns) for p in self.root.rglob("*") if p.is_file())
        scan_projects(self.root)
        after = sorted((p, p.stat().st_mtime_ns) for p in self.root.rglob("*") if p.is_file())
        self.assertEqual(before, after)


@unittest.skipUnless(REAL_PROJECTS.is_dir(), "no CrealityScan projects on this machine")
class RealProjectsTest(unittest.TestCase):
    """Milestone 1 on the owner's real folder: the four preview-only projects are flagged."""

    def test_preview_only_projects_flagged(self):
        projects = {p.name: p for p in scan_projects(REAL_PROJECTS)}
        for name in ("Project_20261109163828", "Project_20261109165313", "Project_20261109165603",
                     "Project_20261109165945"):
            if name in projects:
                self.assertTrue(projects[name].preview_only, name)
        lid = projects.get("Project_20261109145213")
        if lid:
            self.assertEqual(len(lid.fused_sessions), 3)
            for s in lid.fused_sessions:
                self.assertTrue(s.fused_header.has_normals and s.fused_header.faces > 0)

    def test_header_of_preview_cloud(self):
        lid = find_project("Project_20261109145213", REAL_PROJECTS)
        h = read_ply_header(lid.sessions[0].model)
        self.assertEqual(h.faces, 0)
        self.assertTrue(h.has_colors)


if __name__ == "__main__":
    unittest.main()
