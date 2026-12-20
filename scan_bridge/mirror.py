"""Mirror a symmetric part's scanned points across its plane of symmetry.

Small features scan badly: the six clips on the lid's black insert (``Project_20261210171338-blktopv2``) are
2-3 mm, black, and stand on the inside of a curved plate, so every scan sees each one from one side only.
The part is mirror symmetric across its width, so each clip has a twin, and the twin was seen from the other
side. ``merge --mirror y`` copies every scanned point across the plane of symmetry and builds the surface from
both sets: each side fills the other's gaps.

The plane is found from the scan, not assumed: the points are mirrored across the middle of the part's box
(laid square as ``prepare`` lays it: X longest, Z shortest), the mirror image is fitted back onto the
points (ICP), and the plane is read from that fit. How symmetric the scan really is (median distance between
the points and their mirror image) is recorded, and over ``MAX_ASYMMETRY_MM`` the mirror is refused: a part
that is not symmetric would be made up.

Mirroring flips handedness on purpose. The mirrored points never stand alone: they are added to the scanned
ones, and the result is checked like any merge (the frame of the part stays a proper rotation).

Writes ``<result>/mirrored/``: fused_points.ply (scanned + mirrored), merged_mesh.ply (Poisson, as
stitch_scans builds it), trimmed_merge.ply (cut back to the points, fallback.py) and gate.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .fallback import TRIMMED, cut_back
from .gate import write_gate

AXES = {"x": 0, "y": 1, "z": 2}
MAX_ASYMMETRY_MM = 0.3
RES_MM = 0.2                     # as the merge recipe (--res 0.2)
FOLDER = "mirrored"


def _o3d():
    import open3d as o3d
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    return o3d


def _square(mesh) -> np.ndarray:
    """The part frame prepare would use (4x4, scan -> part), from a light copy of the merge."""
    from .prepare import square_frame
    light = mesh.simplify_quadric_decimation(20_000) if len(mesh.triangles) > 20_000 else mesh
    T, _ = square_frame(np.asarray(light.vertices), np.asarray(light.triangles))
    return T


def find_plane(P, N, axis: int, T) -> dict:
    """The plane of symmetry nearest to the part frame's plane ``axis`` = 0, in scan coordinates."""
    o3d = _o3d()
    R, t = T[:3, :3], T[:3, 3]
    n0 = R[axis]                                         # the part axis, in scan coordinates
    d0 = -t[axis]                                        # plane n0 . x = d0 is the box's middle
    H0 = np.eye(4)
    H0[:3, :3] -= 2 * np.outer(n0, n0)
    H0[:3, 3] = 2 * d0 * n0
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P @ H0[:3, :3].T + H0[:3, 3]))
    dst = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    dst.normals = o3d.utility.Vector3dVector(N)
    A = np.eye(4)
    reg = o3d.pipelines.registration
    for dist in (2.0, 1.0, 0.5):
        r = reg.registration_icp(src, dst, dist, A, reg.TransformationEstimationPointToPlane(),
                                 reg.ICPConvergenceCriteria(max_iteration=60))
        A = r.transformation
    M = A @ H0                                           # the mirror that fits: a reflection and a small fix
    w, v = np.linalg.eig(M[:3, :3])
    n = np.real(v[:, np.argmin(np.abs(w + 1))])
    n /= np.linalg.norm(n)
    if n @ n0 < 0:
        n = -n
    X = P
    MX = X @ M[:3, :3].T + M[:3, 3]
    d = float(np.median(((X + MX) / 2) @ n))
    tilt = float(np.degrees(np.arccos(np.clip(abs(n @ n0), -1, 1))))
    return {"normal": n.tolist(), "offset": d, "tilt_from_box_deg": round(tilt, 3),
            "shift_from_box_mm": round(d - d0, 3), "icp_fitness": round(float(r.fitness), 3)}


def reflect(P, n, d):
    n = np.asarray(n)
    return P - 2 * np.outer(P @ n - d, n)


def mirror_result(result_dir, axis="y", log=print, max_asymmetry=MAX_ASYMMETRY_MM) -> dict:
    """Write <result_dir>/mirrored/ from <result_dir>'s merge. Returns its gate (written there too)."""
    o3d = _o3d()
    from scipy.spatial import cKDTree
    result_dir = Path(result_dir)
    out = result_dir / FOLDER
    out.mkdir(parents=True, exist_ok=True)
    gate = json.loads((result_dir / "gate.json").read_text())
    k = AXES[axis]
    log(f"== Mirroring across the part's {axis.upper()} middle (it is symmetric there)")
    source = gate.get("part_source", "merged_mesh.ply")
    T = _square(o3d.io.read_triangle_mesh(str(result_dir / source)))
    pcd = o3d.io.read_point_cloud(str(result_dir / "fused_points.ply"))
    P, N = np.asarray(pcd.points), np.asarray(pcd.normals)
    plane = find_plane(P, N, k, T)
    n, d = np.asarray(plane["normal"]), plane["offset"]
    MP = reflect(P, n, d)
    dist, _ = cKDTree(P).query(MP)
    asym = {"median_mm": round(float(np.median(dist)), 3), "p95_mm": round(float(np.percentile(dist, 95)), 3),
            "over_0.5mm_pct": round(100 * float((dist > 0.5).mean()), 1)}
    log(f"  plane of symmetry: {plane['tilt_from_box_deg']:.2f} deg and {plane['shift_from_box_mm']:+.2f} mm from "
        f"the middle of the part's box")
    log(f"  the scan against its mirror image: median {asym['median_mm']:.3f} mm, 95% within {asym['p95_mm']:.3f} mm, "
        f"{asym['over_0.5mm_pct']:.1f}% over 0.5 mm apart (what one side saw and the other did not, or real asymmetry)")
    info = {"axis": axis, "plane": plane, "asymmetry": asym, "source_result": str(result_dir)}
    if asym["median_mm"] > max_asymmetry:
        reason = (f"the part is not symmetric enough to mirror: median {asym['median_mm']:.3f} mm between the scan and "
                  f"its mirror image (limit {max_asymmetry:g} mm)")
        log(f"  ! {reason}")
        g = {**gate, "verdict": "refused", "pass": False, "prepare_allowed": False, "mirror": info,
             "reasons": list(gate.get("reasons", [])) + [reason]}
        write_gate(out, g)
        return g
    MN = N - 2 * np.outer(N @ n, n)
    both = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack([P, MP])))
    both.normals = o3d.utility.Vector3dVector(np.vstack([N, MN]))
    both = both.voxel_down_sample(RES_MM)
    o3d.io.write_point_cloud(str(out / "fused_points.ply"), both)
    ext = float(np.max(both.get_max_bound() - both.get_min_bound()))
    depth = int(np.clip(np.ceil(np.log2(1.1 * ext / RES_MM)), 8, 12))
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(both, depth=depth, scale=1.1)
    cl, n_tri, _ = mesh.cluster_connected_triangles()
    cl, n_tri = np.asarray(cl), np.asarray(n_tri)
    mesh.remove_triangles_by_mask(cl != int(np.argmax(n_tri)))
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(out / "merged_mesh.ply"), mesh)
    log(f"  {len(P):,d} scanned + {len(P):,d} mirrored points -> {len(both.points):,d} at {RES_MM} mm; "
        f"Poisson depth {depth}, {len(mesh.triangles):,d} triangles")
    trim = cut_back(out, log=log)
    g = {**gate, "verdict": "mirrored", "part_source": TRIMMED, "cap_openings": True, "prepare_allowed": True,
         "mirror": info, "fallback": trim}
    g["warnings"] = list(gate.get("warnings", [])) + [
        f"mirrored across the part's {axis.upper()} middle: each side's scanned points fill the other's gaps; "
        f"the scan was {asym['median_mm']:.3f} mm (median) from its mirror image"]
    write_gate(out, g)
    return g
