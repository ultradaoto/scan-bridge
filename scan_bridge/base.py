"""Cut away the platform a part was scanned on.

Scanned with markers on a flat platform (marker tracking), a fused scan holds the platform too: a disc far
larger than the part. Left in, it rules the alignment: two scans line up platform on platform, and a part
flipped between them lands on itself the wrong way round (``Project_20261210155456-fullclosecalc-v2``: the
merge came out 367 x 366 x 72 mm with the scans 0.39 mm apart; with the platform cut away each scan is the
192 x 85 mm calculator).

Each staged scan is checked for a platform: its largest planes in turn (RANSAC, 0.5 mm, on 1 mm voxels; up
to four, while they hold 10 % of the scan), because a part standing on its edge shows its own faces as
bigger planes than the platform (scan 4 of that project: the calculator's two faces 13.7 % and 13.3 %, the
platform 13.0 %). A plane counts as a platform only if

* it holds at least 10 % of the scan;
* its normals face the rest of the scan: the part stands on it. A part's own flat face (a plate scanned with
  the table already excluded) faces away from the rest of the part, so it is never cut;
* it reaches well past the part: its footprint at least 1.5 times the part's (stray specks left out of the
  part's). On every scan up to 2026-12-10 the planes that faced the rest of the scan were 0.98x or less
  (floors inside shells), the two platforms 2.0x and 2.2x.

A platform can stand on another: a turntable disc on its base (``Project_20261210171338-blktopv2``: the
disc 13.5 mm over the base ring). Two things keep that from hiding it:

* when most of what lies under a plane is one flat layer parallel to it (a base, a table), that layer is
  left out of "faces the rest of the scan": the disc then faces the part, and the cut takes the base too;
* if the base is found first, the check runs again on what is left after the cut, up to three times; a
  further platform must be parallel to the one cut (within about 18 degrees), so a part's own faces are
  never taken for one.

A part propped on a support (putty, a rod) can't be told from it by planes. ``merge --support N=MM``
cuts everything less than MM above the platform from scan N as well (blktopv2: a round rod about 5 mm
high under the edge-on scans, a putty block about 10 mm high under the flipped one); the other scans
supply the part's surface that goes with it.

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
MAX_PLANES = 4
VERSION = 4                      # cached results from another version are redone
MIN_FACING = 0.8
MIN_FOOTPRINT_RATIO = 1.5
CUT_MM = 0.8
KEEP_PIECE = 0.05
MAX_LEVELS = 3
MIN_STAGE = 0.8                  # share of what lies under a plane that must be one flat parallel layer
MIN_PARALLEL = 0.95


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


def _judge(P, N, plane, inl) -> dict:
    """Is this plane a platform the part stands on? P, N: every voxel point and normal of the scan."""
    a, d = np.asarray(plane[:3], float), float(plane[3])
    k = np.linalg.norm(a)
    a, d = a / k, d / k
    if (N[inl] @ a).sum() < 0:                   # point the plane's normal the way its surface faces
        a, d = -a, -d
    share = len(inl) / len(P)
    s = P @ a + d
    above, below = s > 2.0, s < -2.0
    stage_mm = None
    if below.sum() >= 100:                       # a base under the platform: one flat layer parallel to it
        depth = float(np.median(s[below]))
        layer = below & (np.abs(s - depth) < 2 * PLANE_MM) & (np.abs(N @ a) > 0.9)
        if layer.sum() >= MIN_STAGE * below.sum():
            below = below & ~layer
            stage_mm = round(-depth, 2)
    facing = above.sum() / max(1, above.sum() + below.sum())
    e1 = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    flat = lambda Q: np.c_[Q @ e1, Q @ e2]   # noqa: E731
    part_area = _hull_area(flat(_without_specks(P[above])))
    ratio = _hull_area(flat(P[inl])) / part_area if part_area > 0 else float("inf")
    info = {"plane_normal": a.round(6).tolist(), "plane_offset": round(d, 6), "share_pct": round(100 * share, 1),
            "facing_part_pct": round(100 * float(facing), 1), "footprint_ratio": round(float(ratio), 2)}
    if stage_mm is not None:
        info["base_under_mm"] = stage_mm
    if share < MIN_SHARE:
        return {"found": False, "reason": f"the plane holds {share:.0%} of the scan", **info}
    if facing < MIN_FACING:
        return {"found": False, "reason": "the plane faces away from the rest of the scan "
                                          "(the part's own face, not a platform)", **info}
    if ratio < MIN_FOOTPRINT_RATIO:
        return {"found": False, "reason": f"the plane is not much wider than the part "
                                          f"({ratio:.1f}x its footprint)", **info}
    return {"found": True, **info}


def find_platform(mesh) -> dict:
    """The platform plane under the part, or why there is none (the largest plane's verdict, and how many
    planes were looked at). Never changes the mesh."""
    o3d = _o3d()
    V = np.asarray(mesh.vertices)
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(V))
    pcd.normals = o3d.utility.Vector3dVector(np.asarray(mesh.vertex_normals))
    pcd = pcd.voxel_down_sample(VOXEL_MM)
    if len(pcd.points) < 100:
        return {"found": False, "reason": "too few points"}
    P, N = np.asarray(pcd.points), np.asarray(pcd.normals)
    left = np.arange(len(P))
    first = None
    for k in range(MAX_PLANES):
        if len(left) < 100:
            break
        o3d.utility.random.seed(1)
        plane, inl = pcd.select_by_index(left).segment_plane(distance_threshold=PLANE_MM, ransac_n=3,
                                                             num_iterations=2000)
        inl = left[np.asarray(inl)]
        verdict = _judge(P, N, plane, inl)
        verdict["plane_rank"] = k + 1
        if verdict["found"]:
            return verdict
        first = first or verdict
        if len(inl) < MIN_SHARE * len(P):
            break
        left = np.setdiff1d(left, inl, assume_unique=True)
    first["planes_checked"] = k + 1
    return first


def _cut(mesh, a, d, below=CUT_MM) -> int:
    """Drop the triangles less than ``below`` over the plane or under it, then the pieces under KEEP_PIECE of
    the largest."""
    V, T = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    mesh.remove_triangles_by_mask(((V @ a + d)[T] < below).any(axis=1))
    mesh.remove_unreferenced_vertices()
    cl, _, area = mesh.cluster_connected_triangles()
    cl, area = np.asarray(cl), np.asarray(area)
    keep = np.flatnonzero(area >= KEEP_PIECE * area.max())
    mesh.remove_triangles_by_mask(~np.isin(cl, keep))
    mesh.remove_unreferenced_vertices()
    return int(len(area) - len(keep))


def strip_platform(src, dst, log=print, name="", support_mm=None) -> dict:
    """Write src to dst without its platform(s), if it has any (else unchanged). Returns what was done.
    ``support_mm``: also cut everything less than this far over the platform (a support the part sat on)."""
    o3d = _o3d()
    src, dst = Path(src), Path(dst)
    mesh = o3d.io.read_triangle_mesh(str(src))
    before = len(mesh.triangles)
    found, dropped, first = [], 0, None
    for _ in range(MAX_LEVELS):
        if len(mesh.triangles) == 0:
            break
        info = find_platform(mesh)
        first = first or info
        if not info["found"]:
            break
        a = np.asarray(info["plane_normal"])
        if found and a @ np.asarray(found[0]["plane_normal"]) < MIN_PARALLEL:
            break
        dropped += _cut(mesh, a, info["plane_offset"])
        found.append(info)
    if not found:
        shutil.copy2(src, dst)
        if support_mm:
            log(f"  ! {name}: no platform found, so the support cut ({support_mm:g} mm) has nothing to measure "
                f"from; the scan is used whole")
        return {"removed": False, "version": VERSION, "support_cut_mm": None, **first}
    top = found[-1]                               # the one the part stood on
    a, d = np.asarray(top["plane_normal"]), top["plane_offset"]
    if support_mm:
        before_support = len(mesh.triangles)
        dropped += _cut(mesh, a, d, below=float(support_mm))
        log(f"  {name}: cut the support too: everything under {support_mm:g} mm above the platform "
            f"({before_support - len(mesh.triangles):,d} triangles)")
    h = np.asarray(mesh.vertices) @ a + d
    size = np.sort(np.asarray(mesh.get_oriented_bounding_box().extent))[::-1]
    o3d.io.write_triangle_mesh(str(dst), mesh)
    out = {"removed": True, "version": VERSION, **top, "levels": len(found), "platforms": found,
           "support_cut_mm": float(support_mm) if support_mm else None,
           "triangles_before": int(before), "triangles": int(len(mesh.triangles)), "pieces_dropped": dropped,
           "part_size_mm": size.round(1).tolist(),
           "part_above_platform_mm": [round(float(h.min()), 2), round(float(h.max()), 2)]}
    what = "the platform it was scanned on" if len(found) == 1 else \
        f"the platform it was scanned on and the {len(found) - 1} under it"
    log(f"  {name}: cut away {what} ({100 * (1 - out['triangles'] / before):.1f}% of the scan); kept "
        f"{out['triangles']:,d} of {before:,d} triangles, a {' x '.join(f'{e:.1f}' for e in size)} mm part")
    return out
