"""A project with one fused scan: no alignment and no Poisson; the scan surface itself becomes the part.

Poisson closes a scan's open underside with surface it invents. On a part scanned lying on the table
that is a bulge: on ``Project_20261109171102`` (one scan, 186.7 x 83.9 x 21.9 mm) it invented 43 % of
the surface and made the part 73.7 mm thick, and the gate refused it. Here the scan is kept as it was
scanned, cleaned the way ``stitch_scans.py`` cleans every scan it loads (loose pieces under 1 % of the
largest dropped, the ragged open edge cut back, with ``stitch_scans.clean_mesh`` itself, imported from
the merge home), and ``prepare`` then caps every opening, the underside included, with a fan. The
gate passes with a warning that the underside is capped; ``prepare`` reports how much of the part's
surface has no scan under it and draws it in the preview.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from .gate import write_gate
from .merge import STALE, home_dir, stage_inputs

# A merge cuts 1.5 mm off each scan's open edges because the other scans cover them. A single scan's
# edge is where it reaches farthest, so every 0.1 mm cut is size lost. On Project_20261109171102 the
# scanned surface measured 188.25 x 81.08 x 17.47 mm untrimmed, 187.61 x 80.51 x 16.49 at 0.5 mm and
# 186.82 x 79.48 x 16.17 at 1.5 mm, while 0.5 mm already halved the ragged edge (12,504 -> 7,029 open
# edges). 0.5 mm it is.
EDGE_MM = 0.5
MIN_PIECE = 0.01
MIN_TRIANGLES = 1_000
POINT_SPACING_MM = 0.2
SURFACE = "scan_surface.ply"


def _stitch_module(home=None):
    path = Path(home or home_dir()) / "stitch_scans.py"
    if path.is_file():
        spec = importlib.util.spec_from_file_location("stitch_scans", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    from . import stitch_scans
    return stitch_scans


def single_scan(project, out, home=None, log=print) -> dict:
    """Clean the project's one fused scan into out/scan_surface.ply + fused_points.ply and gate it."""
    import open3d as o3d
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in (*STALE, SURFACE, "merged_mesh.ply", "fused_points.ply"):
        (out / name).unlink(missing_ok=True)
    session = project.fused_sessions[0]
    log(f"== One fused scan in {project.name}: no alignment, no Poisson; the scan surface becomes the part")
    staged = stage_inputs(project, session.index, out, log=log)

    mesh = o3d.io.read_triangle_mesh(staged[0]["file"])
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    before = len(mesh.triangles)
    trimmed = _stitch_module(home).clean_mesh(mesh, EDGE_MM, MIN_PIECE)
    mesh.compute_vertex_normals()
    log(f"  {before:,d} triangles; trimmed {trimmed * 100:.1f}% of the surface (ragged edges, loose pieces); "
        f"{len(mesh.triangles):,d} left")
    o3d.io.write_triangle_mesh(str(out / SURFACE), mesh)
    # points spread evenly over the scanned surface, 0.2 mm apart as stitch_scans samples a scan
    n = int(np.clip(mesh.get_surface_area() / POINT_SPACING_MM ** 2, 50_000, 2_000_000))
    pcd = mesh.sample_points_uniformly(number_of_points=n, use_triangle_normal=True)
    o3d.io.write_point_cloud(str(out / "fused_points.ply"), pcd)

    tri = np.asarray(mesh.triangles)
    edges = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    _, uses = np.unique(edges, axis=0, return_counts=True)
    open_edges = int((uses == 1).sum())
    ext = (mesh.get_max_bound() - mesh.get_min_bound()).round(2).tolist() if len(tri) else [0, 0, 0]

    checks = [
        {"check": "one_scan", "pass": True, "detail": "one fused scan: nothing to align, no Poisson"},
        {"check": "surface_present", "pass": len(tri) >= MIN_TRIANGLES,
         "detail": f"{len(tri):,d} triangles after trimming (at least {MIN_TRIANGLES:,d} needed)"},
    ]
    warnings = []
    if open_edges:
        warnings.append(f"the scan is open ({open_edges:,d} open edges): prepare caps every opening flat, "
                        "the underside included; check the preview")
    failed = [c for c in checks if not c["pass"]]
    gate = {"project": project.name, "project_dir": str(project.dir), "reference_session": session.index,
            "inputs": staged, "single_scan": True, "part_source": SURFACE, "cap_openings": True,
            "trimmed_fraction": round(float(trimmed), 4), "open_edges": open_edges, "size_mm": ext,
            "verdict": "fail" if failed else "pass", "pass": not failed, "checks": checks,
            "warnings": warnings, "reasons": [c["detail"] for c in failed]}
    write_gate(out, gate)
    return gate
