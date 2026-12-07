"""Hand a gated merge to a CAD program: mesh copies at sizes it accepts, the points, and a script.

Written into ``<result_dir>/solidcraft/`` by default:

* ``<part>_full.obj`` / ``.stl``: the whole merge (2 to 3 million triangles),
  the reference body. OBJ carries vertex normals (``f v//vn``); SolidCraft
  keeps OBJ normals but drops PLY normals on mesh insert.
* ``<part>_300k.obj`` / ``.stl``: the 300,000-triangle CAD copy.
* ``<part>_50k.obj`` / ``.stl``: at most 50,000 triangles, the most
  ``mesh.convert`` (method standard) takes.
* ``fused_points.ply``: the scanned points the merge was built from, for
  ``pointcloud.deviation`` against a rebuilt solid.
* ``solidcraft_insert.json``: a ``solidcraft-cli run`` script that inserts the
  full mesh body and the point cloud, both in the file's own coordinates (the
  reference scan's frame), so they line up.
* ``handoff.json``: what was written, triangle counts, how far each copy
  strays from the full mesh, and the exact command line to run.

Command and parameter names come from SolidCraft's own sources
(``crates/engine/src/cmd/file.rs``: ``file.insert_mesh`` path/name/origin;
``crates/engine/src/cmd/point_cloud.rs``: ``pointcloud.insert``
path/name/units/up/center; ``docs/scripts.md``: the ``{"commands": [...]}``
layout, ``--script-relative`` and ``--save``).
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LIGHT_TRIANGLES = 300_000
CONVERT_LIMIT = 50_000            # mesh.convert, method standard, takes at most this many triangles
INSERT_LIMIT = 20_000_000         # triangles per mesh body


class GateNotPassed(RuntimeError):
    pass


def _open_edges(mesh) -> int:
    tri = np.asarray(mesh.triangles)
    edges = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    _, uses = np.unique(edges, axis=0, return_counts=True)
    return int((uses == 1).sum())


def _write_pair(mesh, base: Path) -> dict:
    """OBJ with vertex normals, then binary STL with facet normals."""
    import open3d as o3d
    mesh.compute_vertex_normals()
    mesh.triangle_normals = o3d.utility.Vector3dVector()          # OBJ cannot hold them; avoids a warning
    obj, stl = base.with_suffix(".obj"), base.with_suffix(".stl")
    if not o3d.io.write_triangle_mesh(str(obj), mesh, write_vertex_normals=True, write_vertex_colors=False,
                                      write_triangle_uvs=False):
        raise OSError(f"could not write {obj}")
    mesh.compute_triangle_normals()
    if not o3d.io.write_triangle_mesh(str(stl), mesh):
        raise OSError(f"could not write {stl}")
    # Poisson output is closed but not always manifold: a few edges carry more than two triangles.
    # mesh.convert refuses what it cannot close; its `repair: true` is the first thing to try then.
    over_shared = len(mesh.get_non_manifold_edges(allow_boundary_edges=True))
    return {"obj": obj.name, "stl": stl.name, "triangles": len(mesh.triangles), "vertices": len(mesh.vertices),
            "open_edges": _open_edges(mesh), "edges_on_3_plus_triangles": over_shared,
            "non_manifold_vertices": len(mesh.get_non_manifold_vertices()),
            "obj_bytes": obj.stat().st_size, "stl_bytes": stl.stat().st_size}


def _deviation(full_scene, mesh, n=100_000) -> dict:
    pts = np.asarray(mesh.sample_points_uniformly(number_of_points=n).points, dtype=np.float32)
    d = full_scene.compute_distance(pts).numpy()
    return {"median_mm": round(float(np.median(d)), 4), "p95_mm": round(float(np.percentile(d, 95)), 4),
            "max_mm": round(float(d.max()), 4)}


def insert_script(full_obj: str, points: str, part: str) -> dict:
    return {"commands": [
        {"command": "file.insert_mesh",
         "params": {"path": full_obj, "name": f"{part} scan", "origin": False}},
        {"command": "pointcloud.insert",
         "params": {"path": points, "name": f"{part} scanned points", "units": "mm", "up": "z", "center": False}},
    ]}


def export_for_cad(result_dir, out=None, part=None, force=False, log=print) -> dict:
    import open3d as o3d
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    result_dir = Path(result_dir).resolve()       # the printed command line must work from any folder
    out = Path(out).resolve() if out else result_dir / "solidcraft"
    gate_file = result_dir / "gate.json"
    gate = json.loads(gate_file.read_text()) if gate_file.is_file() else None
    if not force and (gate is None or not gate.get("pass")):
        why = "no gate.json (run scan_bridge merge or gate --write first)" if gate is None else \
            "the gate failed: " + "; ".join(gate.get("reasons", []))
        raise GateNotPassed(f"not exporting {result_dir}: {why}")
    part = re.sub(r"[^A-Za-z0-9_.-]+", "_", part or result_dir.resolve().name)
    out.mkdir(parents=True, exist_ok=True)
    o3d.utility.random.seed(0)

    log(f"== Writing CAD hand-off files to {out}")
    full = o3d.io.read_triangle_mesh(str(result_dir / "merged_mesh.ply"))
    if len(full.triangles) == 0:
        raise FileNotFoundError(f"{result_dir / 'merged_mesh.ply'} has no triangles")
    if len(full.triangles) > INSERT_LIMIT:
        raise ValueError(f"{len(full.triangles):,d} triangles is over the {INSERT_LIMIT:,d} per mesh body limit")
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(full))

    copies = {}
    copies["full"] = _write_pair(o3d.geometry.TriangleMesh(full), out / f"{part}_full")
    log(f"  full: {copies['full']['triangles']:,d} triangles")

    light_stl = result_dir / "merged_mesh_light.stl"
    if light_stl.is_file():
        light = o3d.io.read_triangle_mesh(str(light_stl))
        light.remove_duplicated_vertices()
        source = light_stl.name
    else:
        light = full.simplify_quadric_decimation(LIGHT_TRIANGLES)
        source = "merged_mesh.ply, decimated"
    copies["300k"] = {**_write_pair(light, out / f"{part}_300k"), "from": source,
                      "vs_full": _deviation(scene, light)}
    log(f"  300k: {copies['300k']['triangles']:,d} triangles, 95% within {copies['300k']['vs_full']['p95_mm']} mm")

    small = light.simplify_quadric_decimation(CONVERT_LIMIT)
    small.remove_degenerate_triangles()
    small.remove_unreferenced_vertices()
    copies["50k"] = {**_write_pair(small, out / f"{part}_50k"), "from": "the 300k copy, decimated",
                     "vs_full": _deviation(scene, small)}
    if copies["50k"]["triangles"] > CONVERT_LIMIT:
        raise ValueError(f"50k copy has {copies['50k']['triangles']:,d} triangles, over the mesh.convert limit")
    log(f"  50k: {copies['50k']['triangles']:,d} triangles, 95% within {copies['50k']['vs_full']['p95_mm']} mm, "
        f"{copies['50k']['open_edges']} open edges")

    points_src = result_dir / "fused_points.ply"
    points = out / "fused_points.ply"
    shutil.copy2(points_src, points)
    pcd = o3d.io.read_point_cloud(str(points))
    log(f"  fused_points.ply: {len(pcd.points):,d} points")

    script = insert_script(copies["full"]["obj"], points.name, part)
    script_file = out / "solidcraft_insert.json"
    script_file.write_text(json.dumps(script, indent=2) + "\n")
    design = out / f"{part}.sc"
    cli = ["solidcraft-cli", "run", "--script-relative", str(script_file), "--save", str(design),
           "--results", "--json-out", str(out / "solidcraft_results.json")]

    bounds = np.asarray(full.get_axis_aligned_bounding_box().get_box_points())
    manifest = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "result_dir": str(result_dir), "part": part,
        "gate": None if gate is None else {"verdict": gate.get("verdict"), "reasons": gate.get("reasons", [])},
        "forced_past_gate": bool(force and (gate is None or not gate.get("pass"))),
        "frame": "the reference scan's own CrealityScan frame, millimetres; mesh and points share it",
        "bounds_mm": [bounds.min(axis=0).round(3).tolist(), bounds.max(axis=0).round(3).tolist()],
        "meshes": copies,
        "points": {"file": points.name, "count": len(pcd.points), "normals": pcd.has_normals()},
        "script": script_file.name,
        "design": design.name,
        "run": cli,
        "status": "script written, not run: no solidcraft-cli binary on this machine",
    }
    (out / "handoff.json").write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"  {script_file.name}: file.insert_mesh {copies['full']['obj']} + pointcloud.insert {points.name}")
    log("  run with: " + " ".join(f'"{c}"' if " " in c else c for c in cli))
    return manifest
