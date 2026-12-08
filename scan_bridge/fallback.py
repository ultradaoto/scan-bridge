"""When the scans line up but the Poisson surface bulged: cut the merge back to where there is scan data.

Poisson closes every gap it is given, and where no scan saw the part it invents surface; with a side
never scanned that surface can bulge far past the part (the thin plate ``Project_20261109154816``:
54 % invented, 206 x 206 x 23 mm for a 124 x 77 x 6 mm plate). If every alignment check passed and
only the surface checks failed (filled-in share, closed, ballooned), the scans themselves are fine:
the merge is cut back to the triangles with a scanned point within 1 mm (the gate's own filled-in
measure), and ``prepare`` caps the openings, so the part is still usable for layout and its verdict
and preview say how much of it is a guess.

On the two merges that bulged, this kept far more real surface than the best single scan:
the thin plate came out 42 % unscanned (one scan alone: 53 %), the small part 25 % (alone: 49 %).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .gate import write_gate

SURFACE_CHECKS = {"filled", "closed", "not_ballooned"}
TRIMMED = "trimmed_merge.ply"
SUPPORT_MM = 1.0


def fallback_allowed(gate: dict) -> bool:
    """True when the gate failed only on the Poisson surface, never on alignment, handedness or a crash."""
    failed = {c["check"] for c in gate.get("checks", []) if not c["pass"]}
    return bool(failed) and failed <= SURFACE_CHECKS


def cut_back(result_dir, log=print) -> dict:
    """Write result_dir/trimmed_merge.ply: the merge without triangles that have no scan point within 1 mm."""
    import open3d as o3d
    from scipy.spatial import cKDTree
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    result_dir = Path(result_dir)
    mesh = o3d.io.read_triangle_mesh(str(result_dir / "merged_mesh.ply"))
    pts = np.asarray(o3d.io.read_point_cloud(str(result_dir / "fused_points.ply")).points)
    V, T = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    support, _ = cKDTree(pts).query(V)
    far = support[T].max(axis=1) > SUPPORT_MM
    before = len(T)
    mesh.remove_triangles_by_mask(far)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(result_dir / TRIMMED), mesh)
    info = {"source": TRIMMED, "triangles_before": int(before), "triangles": int(len(mesh.triangles)),
            "removed_pct": round(100 * float(far.mean()), 1), "support_mm": SUPPORT_MM}
    log(f"  cut the merge back to the scanned surface: removed {info['removed_pct']}% of its triangles "
        f"(no scan within {SUPPORT_MM:g} mm), {info['triangles']:,d} left -> {TRIMMED}")
    return info


def apply_fallback(result_dir, gate: dict, log=print) -> dict:
    """Cut the merge back and mark the gate so prepare may go on from trimmed_merge.ply."""
    log("== Fallback: the scans line up, only the Poisson surface failed")
    info = cut_back(result_dir, log=log)
    gate = dict(gate)
    gate.update(verdict="fallback", fallback=info, part_source=TRIMMED, cap_openings=True, prepare_allowed=True)
    gate["warnings"] = list(gate.get("warnings", [])) + [
        "the Poisson surface failed, so the part is built from the merge cut back to the scanned surface, with "
        "its openings capped; the preview and verdict say how much is a guess"]
    write_gate(result_dir, gate)
    return gate
