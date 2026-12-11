"""Filling the gaps: the fallback for a bulged merge, which sides are missing, and adding a rescan."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

try:
    import open3d as o3d
except ImportError:          # pragma: no cover
    o3d = None

from helpers import HOME, make_project

from scan_bridge.cli import main, scans_changed
from scan_bridge.projects import read_project


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue() + err.getvalue()


def gate_with(failed, extra=()):
    names = ["report_present", "transforms_present", "all_scans_aligned", "median:scan2", "filled", "closed",
             "not_ballooned", *extra]
    checks = [{"check": n, "pass": n not in failed, "detail": ""} for n in names]
    return {"pass": not failed, "verdict": "fail" if failed else "pass", "checks": checks,
            "reasons": [f"{n} failed" for n in failed], "warnings": []}


class FallbackRuleTest(unittest.TestCase):
    def test_only_surface_failures_qualify(self):
        from scan_bridge.fallback import fallback_allowed
        self.assertTrue(fallback_allowed(gate_with({"filled", "not_ballooned"})))
        self.assertTrue(fallback_allowed(gate_with({"closed"})))
        self.assertFalse(fallback_allowed(gate_with(set())))                       # nothing to fall back from
        self.assertFalse(fallback_allowed(gate_with({"filled", "all_scans_aligned"})))
        self.assertFalse(fallback_allowed(gate_with({"median:scan2"})))
        self.assertFalse(fallback_allowed(gate_with({"filled", "merge_ran"}, extra=("merge_ran",))))


@unittest.skipIf(o3d is None, "open3d not installed")
class FallbackTest(unittest.TestCase):
    """A merge whose lower part was never scanned and bulged: it is cut back, capped and prepared."""

    def test_bulge_is_cut_back_and_capped(self):
        from scan_bridge.fallback import TRIMMED, apply_fallback
        from scan_bridge.prepare import prepare_part
        with tempfile.TemporaryDirectory() as d:
            res = Path(d) / "result_part"
            res.mkdir()
            # 0.8 mm triangles: the cut-back rim zigzags by one row of triangles, and the flat-cap test
            # allows 1 mm (real merges are meshed at 0.2 mm, so their cut rim is flatter still)
            m = o3d.geometry.TriangleMesh.create_box(width=60, height=40, depth=50).subdivide_midpoint(6)
            m.compute_vertex_normals()
            o3d.io.write_triangle_mesh(str(res / "merged_mesh.ply"), m)
            pts = m.sample_points_uniformly(80000, use_triangle_normal=True)
            keep = np.asarray(pts.points)[:, 2] >= 30.0                  # the scans only saw the top 20 mm
            o3d.io.write_point_cloud(str(res / "fused_points.ply"), pts.select_by_index(np.flatnonzero(keep)))
            gate = gate_with({"filled", "not_ballooned"})
            (res / "gate.json").write_text(json.dumps(gate))

            gate = apply_fallback(res, gate, log=lambda *_: None)
            self.assertEqual(gate["verdict"], "fallback")
            self.assertFalse(gate["pass"])
            self.assertTrue(gate["prepare_allowed"])
            self.assertEqual(json.loads((res / "gate.json").read_text())["part_source"], TRIMMED)
            self.assertGreater(gate["fallback"]["removed_pct"], 30)

            out = prepare_part(res, part="block", triangles=4000, run=False, log=lambda *_: None)
            self.assertFalse(out["forced_past_gate"])
            self.assertEqual(out["source"]["file"], TRIMMED)
            self.assertTrue(out["part_mesh"]["closed"])
            np.testing.assert_allclose(sorted(out["part_mesh"]["size_mm"]), [20, 40, 60], atol=2.0)
            self.assertGreater(out["flat_cap_pct"], 20)                  # the cut is flat: a cap, not a guess
            side, pct = next(iter(out["preview"]["missing_by_side"].items()))
            self.assertIn(side, ("-Z", "+Z"))
            self.assertGreater(pct, 80)


class MissingSideTest(unittest.TestCase):
    def test_underside_is_named(self):
        from scan_bridge.preview import missing_by_side, rescan_advice
        n = np.array([[0, 0, -1.0], [0, 0, 1.0], [1.0, 0, 0], [0, -0.9, 0.3]])
        area = np.array([8.0, 5.0, 2.0, 1.0])
        unscanned = np.array([True, False, True, False])
        sides = missing_by_side(n, area, unscanned)
        self.assertEqual(sides, {"-Z": 80.0, "+X": 20.0})
        text = rescan_advice(sides)
        self.assertIn("underside", text)
        self.assertIn("+X end 20%", text)
        self.assertEqual(missing_by_side(n, area, np.zeros(4, bool)), {})
        self.assertEqual(rescan_advice({"-Z": 95.0, "+Y": 5.0}), "show the scanner the underside (-Z, the side "
                                                                 "it rests on) 95%")


@unittest.skipUnless((HOME / "stitch_scans.py").is_file(), "stitch_scans.py (the merge home) is not here")
class AddProjectTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.projects = self.root / "projects"
        make_project(self.projects, "Project_20261201100000", [("sMain", "fused")])
        make_project(self.projects, "Project_20261202113344", [("sRe1", "fused"), ("sRe2", "fused")])
        make_project(self.projects, "Project_20261202120000", [("sPrev", "preview")])
        self.out = self.root / "out"

    def tearDown(self):
        self.tmp.cleanup()

    def test_rescan_project_joins_the_merge(self):
        code, text = run(["merge", "100000", "--add", "113344", "--projects-dir", str(self.projects),
                          "--out", str(self.out), "--dry-run"])
        self.assertEqual(code, 0, text)
        self.assertNotIn("one fused scan", text)                       # not the one-scan path any more
        inputs = json.loads((self.out / "inputs" / "inputs.json").read_text())
        self.assertEqual(inputs["added_projects"], ["Project_20261202113344"])
        self.assertEqual([s["name"] for s in inputs["scans"]], ["scan1", "p113344_scan1", "p113344_scan2"])
        self.assertEqual([s["role"] for s in inputs["scans"]], ["reference", "detail", "detail"])
        self.assertEqual(inputs["scans"][2]["project"], "Project_20261202113344")
        for s in inputs["scans"]:
            self.assertTrue(Path(s["file"]).is_file())

    def test_bad_additions_are_refused(self):
        for spec, why in (("100000", "already in this merge"), ("120000", "no fused scan")):
            code, text = run(["merge", "100000", "--add", spec, "--projects-dir", str(self.projects),
                              "--out", str(self.out), "--dry-run"])
            self.assertEqual(code, 2)
            self.assertIn(why, text)
        self.assertFalse(self.out.exists())


class RescanDetectionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.projects = self.root / "projects"
        self.home = self.root / "home"
        self._env = os.environ.get("SCAN_BRIDGE_HOME")
        os.environ["SCAN_BRIDGE_HOME"] = str(self.home)

    def tearDown(self):
        if self._env is None:
            os.environ.pop("SCAN_BRIDGE_HOME", None)
        else:
            os.environ["SCAN_BRIDGE_HOME"] = self._env
        self.tmp.cleanup()

    def done_before(self, name, session_ids, passed=True, added=(), reference=1, **extra):
        res = self.home / "result_bridge" / name
        (res / "part").mkdir(parents=True)
        (res / "part" / "prepare.json").write_text("{}")
        (res / "gate.json").write_text(json.dumps({
            "pass": passed, "added_projects": list(added), "reference_session": reference,
            "inputs": [{"name": f"scan{k}", "session_id": sid} for k, sid in enumerate(session_ids, 1)], **extra}))

    def test_scans_changed(self):
        p = read_project(make_project(self.projects, "Project_20261203090000", [("sA", "fused"), ("sB", "fused")]))
        q = read_project(make_project(self.projects, "Project_20261203100000", [("sC", "fused")]))
        by_name = {p.name: p, q.name: q}
        self.assertEqual(scans_changed(p, None, by_name), "")
        self.assertEqual(scans_changed(p, {"inputs": [{"session_id": "sA"}, {"session_id": "sB"}]}, by_name), "")
        self.assertIn("1 new scan added", scans_changed(p, {"inputs": [{"session_id": "sA"}]}, by_name))
        self.assertIn("removed", scans_changed(p, {"inputs": [{"session_id": s} for s in "sA sB sX".split()]},
                                               by_name))
        merged = {"inputs": [{"session_id": s} for s in ("sA", "sB")], "added_projects": [q.name]}
        self.assertIn("1 new scan added", scans_changed(p, merged, by_name))     # the added project's scan
        merged["inputs"].append({"session_id": "sC"})
        self.assertEqual(scans_changed(p, merged, by_name), "")

    def test_a_left_out_scan_is_not_new(self):
        p = read_project(make_project(self.projects, "Project_20261203090000",
                                      [("sA", "fused"), ("sB", "fused"), ("sC", "fused")]))
        c = next(x for x in p.fused_sessions if x.id == "sC")
        gate = {"inputs": [{"session_id": "sA"}, {"session_id": "sB"}], "left_out": [c.index]}
        self.assertEqual(scans_changed(p, gate, {p.name: p}), "")
        gate["left_out"] = []
        self.assertIn("1 new scan added", scans_changed(p, gate, {p.name: p}))

    def test_new_reruns_a_project_that_gained_a_scan(self):
        make_project(self.projects, "Project_20261203090000", [("sA", "fused"), ("sB", "fused")])
        make_project(self.projects, "Project_20261203100000", [("sC", "fused")])
        make_project(self.projects, "Project_20261203110000", [("sD", "fused"), ("sE", "fused")])
        make_project(self.projects, "Project_20261203120000", [("sF", "fused"), ("sG", "fused")])
        self.done_before("Project_20261203090000", ["sA", "sB", "sC"], added=["Project_20261203100000"])
        self.done_before("Project_20261203110000", ["sD"], passed=False)        # failed, then rescanned
        self.done_before("Project_20261203120000", ["sF", "sG"])
        code, text = run(["new", "--projects-dir", str(self.projects), "--dry-run"])
        self.assertEqual(code, 0)
        self.assertIn("1 project(s) to run: Project_20261203110000 (1 new scan added since the last merge)", text)
        self.assertIn("Project_20261203100000  merged into Project_20261203090000", text)
        self.assertIn("Project_20261203120000  done before", text)

    def test_rerun_keeps_the_reference(self):
        from unittest import mock
        make_project(self.projects, "Project_20261204090000", [("sA", "fused"), ("sB", "fused"), ("sC", "fused")])
        self.done_before("Project_20261204090000", ["sA", "sB"], reference=2,   # sC added since
                         supports={"2": 7.0}, left_out=[1])
        calls = []
        real_main = main

        def spy(argv=None):
            if argv and argv[0] == "merge":
                calls.append(argv)                          # a real merge clears the old part
                (self.home / "result_bridge" / argv[1] / "part" / "prepare.json").unlink()
                return 1
            return real_main(argv)
        with mock.patch("scan_bridge.cli.main", side_effect=spy):
            run(["new", "--projects-dir", str(self.projects), "--no-solidcraft"])
        self.assertEqual(len(calls), 1)
        self.assertIn("--reference", calls[0])
        self.assertEqual(calls[0][calls[0].index("--reference") + 1], "2")
        self.assertEqual(calls[0][calls[0].index("--support") + 1], "2=7")
        self.assertEqual(calls[0][calls[0].index("--leave-out") + 1], "1")


if __name__ == "__main__":
    unittest.main()
