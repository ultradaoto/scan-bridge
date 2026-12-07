"""Surface distance between two meshes, both ways, in millimetres."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _load(path):
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(str(path))
    if len(mesh.triangles) == 0:
        raise ValueError(f"{path}: no triangles")
    return mesh


def _one_way(src, dst, n, seed):
    import open3d as o3d
    o3d.utility.random.seed(seed)
    pts = np.asarray(src.sample_points_uniformly(number_of_points=n).points, dtype=np.float32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(dst))
    return scene.compute_distance(pts).numpy()


def mesh_distance(a, b, n=200_000, seed=0) -> dict:
    """Sample n points on each mesh and measure the distance to the other one.

    ``median_mm`` is the larger of the two one-way medians, so a mesh that only
    covers part of the other cannot look like a match.
    """
    ma, mb = _load(a), _load(b)
    ab = _one_way(ma, mb, n, seed)
    ba = _one_way(mb, ma, n, seed + 1)
    return {
        "this": str(a), "other": str(b), "samples": n,
        "median_mm": round(float(max(np.median(ab), np.median(ba))), 5),
        "this_to_other": {"median_mm": round(float(np.median(ab)), 5), "p95_mm": round(float(np.percentile(ab, 95)), 5),
                          "max_mm": round(float(ab.max()), 4)},
        "other_to_this": {"median_mm": round(float(np.median(ba)), 5), "p95_mm": round(float(np.percentile(ba, 95)), 5),
                          "max_mm": round(float(ba.max()), 4)},
    }


def merged_mesh_of(folder_or_file) -> Path:
    """The full merged mesh of a stitch result folder (or the file itself)."""
    p = Path(folder_or_file)
    if p.is_file():
        return p
    for name in ("merged_mesh.ply", "merged_mesh.stl"):
        if (p / name).is_file():
            return p / name
    raise FileNotFoundError(f"no merged_mesh.ply or merged_mesh.stl in {p}")
