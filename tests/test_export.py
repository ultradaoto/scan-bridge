"""Milestone 3 hand-off files, on a small synthetic merge folder."""

import json
import tempfile
import unittest
from pathlib import Path

try:
    import open3d as o3d
except ImportError:          # pragma: no cover
    o3d = None

from scan_bridge.export import CONVERT_LIMIT, GateNotPassed, export_for_cad

# Names read from SolidCraft's command specs (crates/engine/src/cmd/file.rs and point_cloud.rs).
KNOWN_PARAMS = {
    "file.insert_mesh": {"path", "name", "up", "units", "origin", "crease_angle_degrees", "geometry"},
    "pointcloud.insert": {"path", "name", "units", "up", "max_points", "center", "point_size", "color_by",
                          "color", "color_range", "height_range", "filters"},
}


@unittest.skipIf(o3d is None, "open3d not installed")
class ExportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "result_part"
        self.dir.mkdir()
        mesh = o3d.geometry.TriangleMesh.create_sphere(radius=20, resolution=120)   # ~28k triangles, closed
        mesh.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(self.dir / "merged_mesh.ply"), mesh)
        pcd = mesh.sample_points_uniformly(5000, use_triangle_normal=True)
        o3d.io.write_point_cloud(str(self.dir / "fused_points.ply"), pcd)

    def tearDown(self):
        self.tmp.cleanup()

    def gate(self, ok):
        (self.dir / "gate.json").write_text(json.dumps({"pass": ok, "verdict": "pass" if ok else "fail",
                                                        "reasons": [] if ok else ["median too high"]}))

    def test_refuses_without_a_passing_gate(self):
        with self.assertRaises(GateNotPassed):
            export_for_cad(self.dir, log=lambda *_: None)
        self.gate(False)
        with self.assertRaises(GateNotPassed):
            export_for_cad(self.dir, log=lambda *_: None)

    def test_files_and_script(self):
        self.gate(True)
        m = export_for_cad(self.dir, part="ball", log=lambda *_: None)
        out = self.dir / "solidcraft"
        for name in ("ball_full.obj", "ball_full.stl", "ball_300k.obj", "ball_300k.stl", "ball_50k.obj",
                     "ball_50k.stl", "fused_points.ply", "solidcraft_insert.json", "handoff.json"):
            self.assertTrue((out / name).is_file(), name)
        self.assertLessEqual(m["meshes"]["50k"]["triangles"], CONVERT_LIMIT)
        self.assertEqual(m["meshes"]["full"]["open_edges"], 0)

        obj = (out / "ball_full.obj").read_text()
        self.assertIn("\nvn ", obj)
        self.assertRegex(obj, r"\nf \d+//\d+ \d+//\d+ \d+//\d+")     # every corner carries its normal

        script = json.loads((out / "solidcraft_insert.json").read_text())
        self.assertEqual([c["command"] for c in script["commands"]], ["file.insert_mesh", "pointcloud.insert"])
        for c in script["commands"]:
            self.assertLessEqual(set(c["params"]), KNOWN_PARAMS[c["command"]], c["command"])
            self.assertTrue((out / c["params"]["path"]).is_file())   # relative to the script (--script-relative)
        self.assertFalse(script["commands"][0]["params"]["origin"])   # both keep the file's frame
        self.assertFalse(script["commands"][1]["params"]["center"])
        self.assertIn("--script-relative", m["run"])
        self.assertTrue(Path(m["run"][m["run"].index("--save") + 1]).is_absolute())


if __name__ == "__main__":
    unittest.main()
