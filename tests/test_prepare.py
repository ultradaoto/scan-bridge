"""The design-ready part: light, closed, laid square, on small synthetic merges."""

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import open3d as o3d
except ImportError:          # pragma: no cover
    o3d = None

from scan_bridge.export import CONVERT_LIMIT, GateNotPassed

KNOWN_PARAMS = {
    "file.insert_mesh": {"path", "name", "up", "units", "origin", "crease_angle_degrees", "geometry"},
    "pointcloud.insert": {"path", "name", "units", "up", "max_points", "center", "point_size", "color_by",
                          "color", "color_range", "height_range", "filters"},
    "mesh.convert": {"body", "tolerance", "method", "repair", "name"},
    "inspect.measure": set(),
}


def rotation(seed=3):
    q = np.random.default_rng(seed).normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def box(w, h, d, levels=4, at=(0, 0, 0)):
    m = o3d.geometry.TriangleMesh.create_box(width=w, height=h, depth=d).subdivide_midpoint(levels)
    m.translate(at)
    return m


@unittest.skipIf(o3d is None, "open3d not installed")
class PrepareTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "result_part"
        self.dir.mkdir()
        self.T = np.eye(4)
        self.T[:3, :3] = rotation()
        self.T[:3, 3] = [140.0, -60.0, 210.0]                 # somewhere in the scanner's space

    def tearDown(self):
        self.tmp.cleanup()

    def write_merge(self, mesh, gate=True):
        mesh = o3d.geometry.TriangleMesh(mesh)
        mesh.transform(self.T)
        mesh.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(self.dir / "merged_mesh.ply"), mesh)
        pcd = mesh.sample_points_uniformly(5000, use_triangle_normal=True)
        o3d.io.write_point_cloud(str(self.dir / "fused_points.ply"), pcd)
        if gate is not None:
            (self.dir / "gate.json").write_text(json.dumps({"pass": gate, "verdict": "pass" if gate else "fail",
                                                            "reasons": [] if gate else ["median too high"]}))
        return mesh

    def prepare(self, **kw):
        from scan_bridge.prepare import prepare_part
        kw.setdefault("triangles", 2000)
        return prepare_part(self.dir, part="block", run=False, log=lambda *_: None, **kw)

    def test_refuses_without_a_passing_gate(self):
        self.write_merge(box(80, 30, 10), gate=None)
        with self.assertRaises(GateNotPassed):
            self.prepare()
        self.write_merge(box(80, 30, 10), gate=False)
        with self.assertRaises(GateNotPassed):
            self.prepare()

    def test_junk_hole_and_frame(self):
        part = box(80, 30, 10)
        tri = np.asarray(part.triangles)
        part.triangles = o3d.utility.Vector3iVector(tri[3:])  # a hole in the skin
        part += o3d.geometry.TriangleMesh.create_sphere(radius=1.0).translate((200, 0, 0))   # loose junk
        scan = self.write_merge(part)
        m = self.prepare()
        out = self.dir / "part"

        pm = m["part_mesh"]
        self.assertTrue(pm["closed"], m["repair_rounds"])
        self.assertEqual(pm["pieces"], 1)
        self.assertLessEqual(pm["triangles"], 2100)
        self.assertGreaterEqual(m["loose_pieces"]["pieces_dropped"], 1)
        np.testing.assert_allclose(pm["size_mm"], [80, 30, 10], atol=0.3)
        self.assertAlmostEqual(pm["volume_cm3"], 24.0, delta=0.3)

        frame = json.loads((out / "part_frame.json").read_text())
        R = np.array(frame["matrix_scan_to_part"])
        self.assertAlmostEqual(np.linalg.det(R[:3, :3]), 1.0, places=6)      # never a mirror
        V = np.asarray(scan.vertices)
        moved = (np.c_[V, np.ones(len(V))] @ R.T)[:, :3]
        moved = moved[np.linalg.norm(moved, axis=1) < 100]                  # the box, not the junk
        self.assertAlmostEqual(moved[:, 2].min(), 0.0, delta=0.1)            # rests on Z = 0
        self.assertAlmostEqual(moved[:, 0].min() + moved[:, 0].max(), 0.0, delta=0.2)   # centred on X
        self.assertAlmostEqual(moved[:, 1].min() + moved[:, 1].max(), 0.0, delta=0.2)   # and Y
        self.assertLess(m["deviation"]["scanned_points_to_part"]["median_mm"], 0.05)

        for name in ("block.obj", "block.stl", "block_points.ply", "part_frame.json", "solidcraft_part.json",
                     "prepare.json"):
            self.assertTrue((out / name).is_file(), name)
        pts = o3d.io.read_point_cloud(str(out / "block_points.ply"))
        P = np.asarray(pts.points)
        self.assertGreater(P[:, 2].min(), -0.5)                              # points moved with the part
        self.assertLess(P[:, 2].max(), 10.5)

    def test_heavier_side_down(self):
        part = box(60, 40, 12, levels=3) + box(6, 40, 30, levels=3, at=(27, 0, 12))   # a plate with a fin
        self.write_merge(part)
        self.prepare(triangles=3000)
        V = np.asarray(o3d.io.read_triangle_mesh(str(self.dir / "part" / "block.stl")).vertices)
        import trimesh
        tm = trimesh.load(str(self.dir / "part" / "block.stl"))
        self.assertLess(tm.center_mass[2], (V[:, 2].max()) / 2)             # the plate is underneath

    def test_budget_never_passes_the_convert_limit(self):
        from scan_bridge.prepare import prepare_part
        with self.assertRaises(ValueError):
            prepare_part(self.dir, triangles=CONVERT_LIMIT + 1, force=True, run=False, log=lambda *_: None)

    def test_script(self):
        self.write_merge(box(80, 30, 10))
        m = self.prepare(with_points=True, convert=True)
        out = self.dir / "part"
        script = json.loads((out / "solidcraft_part.json").read_text())
        names = [c["command"] for c in script["commands"]]
        self.assertEqual(names, ["file.insert_mesh", "pointcloud.insert", "mesh.convert", "inspect.measure"])
        for c in script["commands"]:
            self.assertLessEqual(set(c["params"]), KNOWN_PARAMS[c["command"]], c["command"])
            if "path" in c["params"]:
                self.assertTrue((out / c["params"]["path"]).is_file())
        self.assertEqual(script["commands"][2]["params"]["body"], "block")    # the body is named after the file
        self.assertIn("--script-relative", m["run"])

    def test_default_script_inserts_the_part_only(self):
        self.write_merge(box(80, 30, 10))
        self.prepare()
        script = json.loads((self.dir / "part" / "solidcraft_part.json").read_text())
        self.assertEqual([c["command"] for c in script["commands"]], ["file.insert_mesh", "inspect.measure"])


@unittest.skipIf(o3d is None, "open3d not installed")
class FanFillTest(unittest.TestCase):
    def test_closes_holes_without_reusing_edges(self):
        from scan_bridge.prepare import fill_holes_fan, health
        m = box(10, 10, 10, levels=2)
        tri = np.asarray(m.triangles)
        m.triangles = o3d.utility.Vector3iVector(np.delete(tri, [0, 1, 40], axis=0))
        self.assertGreater(health(m)["open_edges"], 0)
        r = fill_holes_fan(m, max_perimeter_mm=100)
        self.assertGreaterEqual(r["filled"], 1)
        h = health(m)
        self.assertEqual(h["open_edges"], 0)
        self.assertEqual(h["edges_on_3_plus_triangles"], 0)
        self.assertTrue(h["winding_consistent"])
        self.assertTrue(h["closed"])

    def test_leaves_big_holes_open(self):
        from scan_bridge.prepare import fill_holes_fan
        m = box(10, 10, 10, levels=2)
        tri = np.asarray(m.triangles)
        m.triangles = o3d.utility.Vector3iVector(tri[1:])
        r = fill_holes_fan(m, max_perimeter_mm=1.0)
        self.assertEqual(r["filled"], 0)
        self.assertEqual(r["left_open"], 1)


@unittest.skipUnless(os.environ.get("SCAN_BRIDGE_SOLIDCRAFT_TESTS") == "1",
                     "set SCAN_BRIDGE_SOLIDCRAFT_TESTS=1 (and SOLIDCRAFT_CLI) to run solidcraft-cli")
class SolidCraftRunTest(unittest.TestCase):
    def test_part_opens_closed_in_solidcraft(self):
        from scan_bridge.prepare import find_solidcraft_cli, prepare_part
        self.assertIsNotNone(find_solidcraft_cli())
        with tempfile.TemporaryDirectory() as d:
            res = Path(d) / "result_part"
            res.mkdir()
            m = box(80, 30, 10)
            m.compute_vertex_normals()
            o3d.io.write_triangle_mesh(str(res / "merged_mesh.ply"), m)
            o3d.io.write_point_cloud(str(res / "fused_points.ply"), m.sample_points_uniformly(5000))
            (res / "gate.json").write_text(json.dumps({"pass": True, "verdict": "pass", "reasons": []}))
            out = prepare_part(res, part="block", triangles=2000, convert=True, run=True, log=lambda *_: None)
            sc = out["solidcraft"]
            self.assertTrue(sc["ok"], sc)
            body = sc["bodies"][0]
            self.assertTrue(body["closed"])
            self.assertAlmostEqual(body["volume_mm3"], 24000, delta=300)


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(o3d is None, "open3d not installed")
class SingleScanTest(unittest.TestCase):
    """A one-scan project: the scan surface is cleaned and its open underside capped, with no Poisson."""

    def test_open_box_is_capped_flat(self):
        from helpers import HOME, make_project
        if not (HOME / "stitch_scans.py").is_file():
            self.skipTest("stitch_scans.py (the merge home) is not here")
        from scan_bridge.cli import main
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = make_project(root / "projects", "Project_20261201120000", [("sOnly", "fused")])
            m = box(60, 40, 20, levels=4)
            V, F = np.asarray(m.vertices), np.asarray(m.triangles)
            bottom = (V[F][:, :, 2] < 1e-6).all(axis=1)                  # the face it stood on: never scanned
            m.triangles = o3d.utility.Vector3iVector(F[~bottom])
            m.remove_unreferenced_vertices()
            m.compute_vertex_normals()
            m.rotate(rotation(5), center=(0, 0, 0))
            o3d.io.write_triangle_mesh(str(folder / "sOnly" / "result" / "Fused.ply"), m)
            out = root / "out"
            code = main(["merge", "120000", "--projects-dir", str(root / "projects"), "--out", str(out),
                         "--no-solidcraft", "--triangles", "3000"])
            self.assertEqual(code, 0)
            gate = json.loads((out / "gate.json").read_text())
            self.assertTrue(gate["single_scan"])
            self.assertTrue(gate["pass"])
            self.assertTrue(any("capps" in w or "caps" in w for w in gate["warnings"]))
            self.assertFalse((out / "merged_mesh.ply").exists())                 # no Poisson
            prep = json.loads((out / "part" / "prepare.json").read_text())
            pm = prep["part_mesh"]
            self.assertTrue(pm["closed"])
            self.assertEqual(prep["source"]["file"], "scan_surface.ply")
            np.testing.assert_allclose(pm["size_mm"], [60, 40, 18.5], atol=1.0)   # 1.5 mm trimmed off the rim
            self.assertGreater(prep["preview"]["no_scan_pct"], 15)                # the cap is reported
            self.assertTrue((out / "part" / prep["preview"]["file"]).is_file())


@unittest.skipIf(o3d is None, "open3d not installed")
class VerdictTest(unittest.TestCase):
    def test_uneven_cap_asks_for_a_look(self):
        from scan_bridge.prepare import prepare_part
        with tempfile.TemporaryDirectory() as d:
            res = Path(d) / "result_part"
            res.mkdir()
            m = box(20, 20, 20, levels=4)
            V, F = np.asarray(m.vertices), np.asarray(m.triangles)
            corner = np.linalg.norm(V[F].mean(axis=1), axis=1) < 9.0      # a hole across three faces
            m.triangles = o3d.utility.Vector3iVector(F[~corner])
            m.remove_unreferenced_vertices()
            m.compute_vertex_normals()
            o3d.io.write_triangle_mesh(str(res / "merged_mesh.ply"), m)
            o3d.io.write_point_cloud(str(res / "fused_points.ply"), m.sample_points_uniformly(20000))
            (res / "gate.json").write_text(json.dumps({"pass": True, "verdict": "pass", "reasons": []}))
            out = prepare_part(res, part="cube", triangles=3000, cap_mm=float("inf"), run=False,
                               log=lambda *_: None)
            self.assertTrue(out["part_mesh"]["closed"])
            self.assertGreater(out["uneven_cap_pct"], 5)
            self.assertEqual(out["verdict"], "check")

    def test_clean_part_is_ready(self):
        from scan_bridge.prepare import prepare_part
        with tempfile.TemporaryDirectory() as d:
            res = Path(d) / "result_part"
            res.mkdir()
            m = box(30, 20, 10, levels=4)
            m.compute_vertex_normals()
            o3d.io.write_triangle_mesh(str(res / "merged_mesh.ply"), m)
            o3d.io.write_point_cloud(str(res / "fused_points.ply"), m.sample_points_uniformly(20000))
            (res / "gate.json").write_text(json.dumps({"pass": True, "verdict": "pass", "reasons": []}))
            out = prepare_part(res, part="block", triangles=3000, run=False, log=lambda *_: None)
            self.assertEqual(out["verdict"], "ready")
