"""Cut away the platform a part was scanned on.

Scanned with markers on a flat platform (marker tracking), a fused scan holds the platform too: a disc far
larger than the part. Left in, it rules the alignment: two scans line up platform on platform, and a part
flipped between them lands on itself the wrong way round (``Project_20261210155456-fullclosecalc-v2``: the
merge came out 367 x 366 x 72 mm with the scans 0.39 mm apart; with the platform cut away each scan is the
192 x 85 mm calculator).

Each staged scan is checked for a platform: its largest plane (RANSAC, 0.5 mm, on 1 mm voxels). The plane
counts as a platform only if

* it holds at least 10 % of the scan;
* its normals face the rest of the scan: the part stands on it. A part's own flat face (a plate scanned with
  the table already excluded) faces away from the rest of the part, so it is never cut;
* it reaches well past the part: its footprint at least 1.5 times the part's (stray specks left out of the
  part's). On every scan up to 2026-12-10 the planes that faced the rest of the scan were 0.98x or less
  (floors inside shells), the two platforms 2.0x and 2.2x.

Then every triangle within 0.8 mm of the plane or under it goes (the platform, its markers, and the lowest
0.8 mm of a part that rests right on it, which the scanner hardly sees anyway), and of what is left the pieces
of at least 5 % of the largest one's area are kept. CrealityScan's own files are never touched: this works on
the staged copy.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

PLANE_MM = 0.5
VOXEL_MM = 1.0
MIN_SHARE = 0.10
MIN_FACING = 0.8
MIN_FOOTPRINT_RATIO = 1.5
CUT_MM = 0.8
KEEP_PIECE = 0.05


def _o3d():
    import open3d as o3d
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    return o3d


def _hull_area(P2) -> float:
    from scipy.spatial import ConvexHull
    if len(P2) < 3:
        return 0.0
    try:
        return float(ConvexHull(P2).volume)       # in 2-D, "volume" is the area
    except Exception:                            # noqa: BLE001 - degenerate (collinear) points
        return 0.0


def _without_specks(P):
    """Drop stray specks (clusters under 2 % of the largest, 3 mm apart): they would widen the part's footprint."""
    if len(P) < 10:
        return P
    o3d = _o3d()
    lab = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).cluster_dbscan(eps=3.0, min_points=5))
    if not (lab >= 0).any():
        return P
    sizes = np.bincount(lab[lab >= 0])
    return P[np.isin(lab, np.flatnonzero(sizes >= 0.02 * sizes.max()))]


def find_platform(mesh) -> dict:
    """The platform plane under the part, or why there is none. Never changes the mesh."""
    o3d = _o3d()
    V = np.asarray(mesh.vertices)
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(V))
    pcd.normals = o3d.utility.Vector3dVector(np.asarray(mesh.vertex_normals))
    pcd = pcd.voxel_down_sample(VOXEL_MM)
    if len(pcd.points) < 100:
        return {"found": False, "reason": "too few points"}
    o3d.utility.random.seed(1)
    plane, inl = pcd.segment_plane(distance_threshold=PLANE_MM, ransac_n=3, num_iterations=2000)
    P, N = np.asarray(pcd.points), np.asarray(pcd.normals)
    a, d = np.asarray(plane[:3], float), float(plane[3])
    k = np.linalg.norm(a)
    a, d = a / k, d / k
    inl = np.asarray(inl)
    if (N[inl] @ a).sum() < 0:                   # point the plane's normal the way its surface faces
        a, d = -a, -d
    share = len(inl) / len(P)
    s = P @ a + d
    above, below = s > 2.0, s < -2.0
    facing = above.sum() / max(1, above.sum() + below.sum())
    e1 = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    flat = lambda Q: np.c_[Q @ e1, Q @ e2]   # noqa: E731
    part_area = _hull_area(flat(_without_specks(P[above])))
    ratio = _hull_area(flat(P[inl])) / part_area if part_area > 0 else float("inf")
    info = {"plane_normal": a.round(6).tolist(), "plane_offset": round(d, 6), "share_pct": round(100 * share, 1),
            "facing_part_pct": round(100 * facing, 1), "footprint_ratio": round(ratio, 2)}
    if share < MIN_SHARE:
        return {"found": False, "reason": f"largest plane holds {share:.0%} of the scan", **info}
    if facing < MIN_FACING:
        return {"found": False, "reason": "the largest plane faces away from the rest of the scan "
                                          "(the part's own face, not a platform)", **info}
    if ratio < MIN_FOOTPRINT_RATIO:
        return {"found": False, "reason": f"the largest plane is not much wider than the part "
                                          f"({ratio:.1f}x its footprint)", **info}
    return {"found": True, **info}


def strip_platform(src, dst, log=print, name="") -> dict:
    """Write src to dst without its platform, if it has one (else unchanged). Returns what was done."""
    o3d = _o3d()
    src, dst = Path(src), Path(dst)
    mesh = o3d.io.read_triangle_mesh(str(src))
    info = find_platform(mesh)
    if not info["found"]:
        shutil.copy2(src, dst)
        return {"removed": False, **info}
    a, d = np.asarray(info["plane_normal"]), info["plane_offset"]
    V, T = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    before = len(T)
    low = ((V @ a + d)[T] < CUT_MM).any(axis=1)
    mesh.remove_triangles_by_mask(low)
    mesh.remove_unreferenced_vertices()
    cl, _, area = mesh.cluster_connected_triangles()
    cl, area = np.asarray(cl), np.asarray(area)
    keep = np.flatnonzero(area >= KEEP_PIECE * area.max())
    mesh.remove_triangles_by_mask(~np.isin(cl, keep))
    mesh.remove_unreferenced_vertices()
    W = np.asarray(mesh.vertices)
    h = W @ a + d
    size = np.sort(np.asarray(mesh.get_oriented_bounding_box().extent))[::-1]
    o3d.io.write_triangle_mesh(str(dst), mesh)
    out = {"removed": True, **info, "triangles_before": int(before), "triangles": int(len(mesh.triangles)),
           "pieces_kept": int(len(keep)), "pieces_dropped": int(len(area) - len(keep)),
           "part_size_mm": size.round(1).tolist(), "part_above_platform_mm": [round(float(h.min()), 2),
                                                                              round(float(h.max()), 2)]}
    log(f"  {name}: cut away the platform it was scanned on ({info['share_pct']:g}% of the scan); kept "
        f"{out['triangles']:,d} of {before:,d} triangles, a {' x '.join(f'{e:.1f}' for e in size)} mm part")
    return out
