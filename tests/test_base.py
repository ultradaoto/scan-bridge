"""The platform a part was scanned on is cut away; a part's own flat face never is."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import open3d as o3d
except ImportError:          # pragma: no cover
    o3d = None


def grid(w, h, step, z=0.0, up=True):
    """A flat w x h sheet of triangles at height z, facing +Z (or -Z), centred on the origin."""
    xs, ys = np.arange(-w / 2, w / 2 + 1e-9, step), np.arange(-h / 2, h / 2 + 1e-9, step)
    X, Y = np.meshgrid(xs, ys)
    V = np.c_[X.ravel(), Y.ravel(), np.full(X.size, z)]
    nx = len(xs)
    F = []
    for j in range(len(ys) - 1):
        for i in range(nx - 1):
            a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i, (j + 1) * nx + i + 1
            F += [[a, b, d], [a, d, c]] if up else [[a, d, b], [a, c, d]]
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(np.array(F)))
    m.compute_vertex_normals()
    return m


def open_tray(w, h, t, z0):
    """A box with its bottom face missing (what a scanner sees from above), standing at height z0."""
    m = o3d.geometry.TriangleMesh.create_box(w, h, t).subdivide_midpoint(4)
    V, F = np.asarray(m.vertices), np.asarray(m.triangles)
    m.triangles = o3d.utility.Vector3iVector(F[~(V[F][:, :, 2] < 1e-6).all(axis=1)])
    m.remove_unreferenced_vertices()
    m.translate((-w / 2, -h / 2, z0))
    m.compute_vertex_normals()
    return m


@unittest.skipIf(o3d is None, "open3d not installed")
class PlatformTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def strip(self, mesh, rotate=True, support_mm=None):
        from scan_bridge.base import strip_platform
        if rotate:                                              # the scanner's frame is never square
            mesh.rotate(o3d.geometry.get_rotation_matrix_from_xyz((0.4, -0.7, 1.1)), center=(0, 0, 0))
            mesh.translate((30.0, -12.0, 250.0))
        src, dst = self.dir / "scan.ply", self.dir / "scan_staged.ply"
        o3d.io.write_triangle_mesh(str(src), mesh)
        info = strip_platform(src, dst, log=lambda *_: None, name="scan1", support_mm=support_mm)
        return info, o3d.io.read_triangle_mesh(str(dst))

    def test_part_on_a_riser_over_a_platform(self):
        scan = grid(260, 260, 2.0) + open_tray(190, 85, 16, z0=9.0)
        scan.compute_vertex_normals()
        info, kept = self.strip(scan)
        self.assertTrue(info["removed"], info)
        size = np.sort(np.asarray(kept.get_oriented_bounding_box().extent))[::-1]
        np.testing.assert_allclose(size, [190, 85, 16], atol=1.0)
        self.assertGreater(info["footprint_ratio"], 1.5)
        lo, hi = info["part_above_platform_mm"]
        self.assertAlmostEqual(lo, 9.0, delta=1.0)
        self.assertAlmostEqual(hi, 25.0, delta=1.0)

    def test_markers_on_the_platform_go_too(self):
        scan = grid(260, 260, 2.0) + open_tray(190, 85, 16, z0=9.0)
        for x, y in ((-115, -110), (110, 100), (-100, 115)):    # little raised discs on the platform
            dot = o3d.geometry.TriangleMesh.create_cylinder(radius=3, height=0.3)
            dot.translate((x, y, 0.15))
            scan += dot
        scan.compute_vertex_normals()
        info, kept = self.strip(scan)
        self.assertTrue(info["removed"])
        size = np.sort(np.asarray(kept.get_oriented_bounding_box().extent))[::-1]
        np.testing.assert_allclose(size, [190, 85, 16], atol=1.0)

    def test_part_standing_on_its_edge(self):
        """Its own faces are bigger planes than the bit of platform the scanner sees: look past them."""
        part = (open_tray(190, 85, 18, z0=0.0)                      # walls
                + grid(190, 85, 2.0, z=18.0)                        # both faces, seen by a bridge scan
                + grid(190, 85, 2.0, z=0.0, up=False))
        part.rotate(o3d.geometry.get_rotation_matrix_from_xyz((np.pi / 2, 0, 0)), center=(0, 0, 0))
        V = np.asarray(part.vertices)
        part.translate((0, 0, 10.0 - V[:, 2].min()))                # standing on a long edge, 10 mm up
        platform = grid(230, 50, 2.0)                               # only a strip of platform in view
        scan = part + platform
        scan.compute_vertex_normals()
        info, kept = self.strip(scan)
        self.assertTrue(info["removed"], info)
        self.assertGreater(info["plane_rank"], 1)
        size = np.sort(np.asarray(kept.get_oriented_bounding_box().extent))[::-1]
        np.testing.assert_allclose(size, [190, 85, 18], atol=1.0)

    def test_turntable_on_a_base(self):
        """The disc the part sits on stands 13.5 mm over a base ring: both go, the part stays."""
        base = grid(300, 300, 3.0)
        V, F = np.asarray(base.vertices), np.asarray(base.triangles)
        base.triangles = o3d.utility.Vector3iVector(F[np.linalg.norm(V[F].mean(axis=1)[:, :2], axis=1) > 80])
        base.remove_unreferenced_vertices()
        disc = grid(150, 150, 2.0, z=13.5)
        V, F = np.asarray(disc.vertices), np.asarray(disc.triangles)
        disc.triangles = o3d.utility.Vector3iVector(F[np.linalg.norm(V[F].mean(axis=1)[:, :2], axis=1) < 75])
        disc.remove_unreferenced_vertices()
        scan = base + disc + open_tray(80, 33, 12, z0=15.5)
        scan.compute_vertex_normals()
        info, kept = self.strip(scan)
        self.assertTrue(info["removed"], info)
        size = np.sort(np.asarray(kept.get_oriented_bounding_box().extent))[::-1]
        np.testing.assert_allclose(size, [80, 33, 12], atol=1.0)
        lo, _ = info["part_above_platform_mm"]
        self.assertAlmostEqual(lo, 2.0, delta=1.0)                  # measured from the disc, not the base

    def test_support_under_the_part(self):
        """A rod the part was propped on is no platform; --support cuts it."""
        rod = o3d.geometry.TriangleMesh.create_cylinder(radius=3, height=100, resolution=40, split=20)
        rod.rotate(o3d.geometry.get_rotation_matrix_from_xyz((0, np.pi / 2, 0)), center=(0, 0, 0))
        rod.translate((0, 0, 3.0))
        scan = grid(260, 260, 2.0) + rod + open_tray(80, 33, 10, z0=6.0)
        scan.compute_vertex_normals()
        info, kept = self.strip(o3d.geometry.TriangleMesh(scan))
        size = np.sort(np.asarray(kept.get_oriented_bounding_box().extent))[::-1]
        self.assertGreater(size[0], 95)                             # the rod is still there
        info, kept = self.strip(scan, support_mm=6.5)
        self.assertEqual(info["support_cut_mm"], 6.5)
        size = np.sort(np.asarray(kept.get_oriented_bounding_box().extent))[::-1]
        np.testing.assert_allclose(size, [80, 33, 9.5], atol=1.0)

    def test_a_parts_own_flat_face_is_kept(self):
        info, kept = self.strip(open_tray(120, 80, 6, z0=0.0))     # a plate: its big top face is the plane
        self.assertFalse(info["removed"])
        self.assertIn("faces away", info["reason"])
        self.assertEqual(len(kept.triangles), len(open_tray(120, 80, 6, z0=0.0).triangles))

    def test_a_floor_inside_a_shell_is_kept(self):
        floor = grid(150, 70, 2.0)                                  # the inside of a tray: floor faces the walls
        walls = open_tray(150, 70, 12, z0=0.0)
        V = np.asarray(walls.vertices)
        walls.vertex_normals = o3d.utility.Vector3dVector(-np.asarray(walls.vertex_normals))
        walls.triangles = o3d.utility.Vector3iVector(np.asarray(walls.triangles)[:, ::-1])
        top = (V[np.asarray(walls.triangles)][:, :, 2] > 12 - 1e-6).all(axis=1)
        walls.triangles = o3d.utility.Vector3iVector(np.asarray(walls.triangles)[~top])
        walls.remove_unreferenced_vertices()
        info, _ = self.strip(floor + walls)
        self.assertFalse(info["removed"], info)
        self.assertIn("not much wider", info["reason"])


if __name__ == "__main__":
    unittest.main()
