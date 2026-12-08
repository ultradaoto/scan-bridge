"""Turn a merged scan into a light, closed part, laid square on the axes, ready for mechanical design.

A merge is 1 to 3 million triangles in the scanner's own coordinates. A CAD program slows to a crawl
on that, and nothing in it can be designed against. ``prepare`` makes the part a CAD program can
live with, with no hand work:

1. keep the part and drop loose junk (pieces under 5 % of the largest piece's area);
2. reduce it to a triangle budget (default 20,000) in two quadric-decimation stages;
3. make it a clean closed solid: no doubled or degenerate triangles, no edge on more than two
   triangles, no bow-tie vertices, holes filled, faces wound outward (repeated until clean);
4. lay it square on the smallest box that fits around it: longest side along X, shortest along
   Z, heavier side down on Z = 0, centred on X and Y (``square=False`` keeps the scanner's frame);
5. measure it: how far the light part strays from the full merge and from the scanned points;
6. write ``<part>.stl`` / ``.obj``, a light copy of the scanned points in the same frame,
   ``part_frame.json`` (scan frame -> part frame), ``prepare.json``, and a SolidCraft script that
   inserts the part only (optionally runs it, and optionally converts the mesh to a solid).

Open3D, trimesh, NumPy and SciPy only (MIT / BSD).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .export import CONVERT_LIMIT, GateNotPassed

DEFAULT_TRIANGLES = 20_000
MIN_PIECE_FRACTION = 0.05        # pieces under this share of the largest piece's area are junk
POINTS_VOXEL_MM = 0.4
POINTS_KEEP_MM = 2.0             # scanned points farther than this from the part are strays (junk, fixtures)
MAX_POINTS = 150_000
CREASE_DEG = 30.0                # SolidCraft shades smoothly across edges below this angle
SOLIDCRAFT_TIMEOUT_S = 900
RESCAN_NO_SCAN_PCT = 25.0        # more of the part's surface than this with no scan under it: rescan
CHECK_UNEVEN_CAP_PCT = 5.0       # more than this capped over uneven rims: usable, but look at the preview
                                 # (a long uneven hole makes a fan that can stand out as a fin)
FLAT_CAP_MM = 1.0                # a hole whose rim lies within this of one plane gets a flat cap: an opening
                                 # where the part sat on the table, a fair guess, so not counted for a rescan


def _o3d():
    import open3d as o3d
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    return o3d


def _edge_uses(tri: np.ndarray) -> np.ndarray:
    edges = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    _, uses = np.unique(edges, axis=0, return_counts=True)
    return uses


def health(mesh) -> dict:
    """What a CAD kernel cares about: closed, manifold, one piece, wound consistently."""
    import trimesh
    tri = np.asarray(mesh.triangles)
    uses = _edge_uses(tri)
    _, counts, _ = mesh.cluster_connected_triangles()
    tm = trimesh.Trimesh(np.asarray(mesh.vertices), tri, process=False)
    h = {"triangles": int(len(tri)), "vertices": int(len(mesh.vertices)),
         "open_edges": int((uses == 1).sum()), "edges_on_3_plus_triangles": int((uses > 2).sum()),
         "non_manifold_vertices": int(len(mesh.get_non_manifold_vertices())),
         "pieces": int(len(counts)), "winding_consistent": bool(tm.is_winding_consistent)}
    h["closed"] = (h["open_edges"] == 0 and h["edges_on_3_plus_triangles"] == 0
                   and h["non_manifold_vertices"] == 0 and h["winding_consistent"])
    h["volume_cm3"] = round(float(tm.volume) / 1000, 3) if h["closed"] else None
    return h


def drop_junk(mesh, min_fraction=MIN_PIECE_FRACTION) -> dict:
    """Remove loose pieces smaller than min_fraction of the largest piece (by area)."""
    ids, counts, areas = mesh.cluster_connected_triangles()
    ids, areas = np.asarray(ids), np.asarray(areas)
    if len(areas) <= 1:
        return {"pieces_dropped": 0, "area_dropped_mm2": 0.0}
    keep = areas >= min_fraction * areas.max()
    mesh.remove_triangles_by_mask(~keep[ids])
    mesh.remove_unreferenced_vertices()
    return {"pieces_dropped": int((~keep).sum()), "area_dropped_mm2": round(float(areas[~keep].sum()), 3)}


def reduce_mesh(mesh, target: int):
    """Quadric decimation in two stages (big merges lose less shape that way)."""
    stages = []
    n = len(mesh.triangles)
    mid = max(10 * target, 200_000)
    if n > 2 * mid:
        mesh = mesh.simplify_quadric_decimation(mid)
        stages.append(len(mesh.triangles))
    if len(mesh.triangles) > target:
        mesh = mesh.simplify_quadric_decimation(target)
        stages.append(len(mesh.triangles))
    return mesh, stages


def _orient_outward(mesh):
    import trimesh
    o3d = _o3d()
    tm = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles), process=True)
    trimesh.repair.fix_winding(tm)
    if tm.is_watertight and tm.volume < 0:
        tm.invert()
    out = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(tm.vertices)),
                                    o3d.utility.Vector3iVector(np.asarray(tm.faces, dtype=np.int32)))
    return out


def _rim_loops(rim) -> list[list[int]]:
    """Split the rim half-edges into simple loops. Where two holes touch at one vertex, the walk
    comes back to a vertex it has already passed: that stretch is cut off as a loop of its own."""
    out = {}
    for a, b in rim:
        out.setdefault(a, []).append(b)
    loops = []
    for start in list(out):
        while out.get(start):
            path, pos, v = [start], {start: 0}, start
            while out.get(v):
                w = out[v].pop()
                if w in pos:                                   # closed a loop: cut it off
                    i = pos[w]
                    if len(path) - i >= 3:
                        loops.append(path[i:])
                    for u in path[i + 1:]:
                        del pos[u]
                    path = path[:i + 1]
                    v = w
                else:
                    pos[w] = len(path)
                    path.append(w)
                    v = w
    return loops


def fill_holes_fan(mesh, max_perimeter_mm: float) -> dict:
    """Close each hole with a fan of triangles to a new vertex at the hole's centre.

    A fan only adds edges to the new vertex, so it can never re-use an edge the mesh already has
    (a filler that joins rim vertices can, and that makes an edge on three triangles). Each fan
    triangle runs the rim edge backwards, so it is wound like its neighbour. Holes longer than
    max_perimeter_mm are left open and counted.
    """
    o3d = _o3d()
    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.triangles)
    half = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    present = set(map(tuple, half))
    rim = [(int(a), int(b)) for a, b in half if (b, a) not in present]
    loops = _rim_loops(rim)
    new_v, new_f, filled, left, flat_mm2, other_mm2 = [], [], 0, 0, 0.0, 0.0
    for loop in loops:
        P = V[loop]
        perim = float(np.linalg.norm(P - np.roll(P, -1, axis=0), axis=1).sum())
        if perim > max_perimeter_mm:
            left += 1
            continue
        c = len(V) + len(new_v)
        centre = P.mean(axis=0)
        new_v.append(centre)
        for a, b in zip(loop, loop[1:] + loop[:1]):          # rim runs a->b; the fan runs b->a
            new_f.append([b, a, c])
        fan = 0.5 * np.linalg.norm(np.cross(P - centre, np.roll(P, -1, axis=0) - centre), axis=1).sum()
        off_plane = np.abs((P - centre) @ np.linalg.svd(P - centre, full_matrices=False)[2][2]).max()
        if off_plane <= FLAT_CAP_MM:
            flat_mm2 += fan
        else:
            other_mm2 += fan
        filled += 1
    if new_v:
        mesh.vertices = o3d.utility.Vector3dVector(np.vstack([V, np.array(new_v)]))
        mesh.triangles = o3d.utility.Vector3iVector(np.vstack([F, np.array(new_f, dtype=np.int32)]))
    return {"filled": filled, "left_open": left, "flat_cap_mm2": round(float(flat_mm2), 2),
            "uneven_cap_mm2": round(float(other_mm2), 2)}


def make_closed(mesh, hole_mm: float, rounds: int = 6):
    """Repeat clean-up until the mesh is closed and manifold, or rounds run out. Returns (mesh, log)."""
    log = []
    for r in range(rounds):
        before = len(mesh.triangles)
        mesh.remove_duplicated_vertices()
        mesh.remove_duplicated_triangles()
        mesh.remove_degenerate_triangles()
        mesh.remove_non_manifold_edges()                       # drops triangles until no edge has 3+
        bad = np.asarray(mesh.get_non_manifold_vertices())
        bowties = len(bad)
        if bowties:                                            # cut the fans out; the fill closes them
            tri = np.asarray(mesh.triangles)
            mesh.remove_triangles_by_mask(np.isin(tri, bad).any(axis=1))
        mesh.remove_unreferenced_vertices()
        junk = drop_junk(mesh)
        h = health(mesh)
        step = {"round": r + 1, "triangles_removed": before - len(mesh.triangles),
                "bow_tie_vertices": bowties, "pieces_dropped": junk["pieces_dropped"],
                "open_edges_before_fill": h["open_edges"]}
        if h["open_edges"]:
            step["holes"] = fill_holes_fan(mesh, max_perimeter_mm=hole_mm)
        mesh = _orient_outward(mesh)
        h = health(mesh)
        step.update(open_edges=h["open_edges"], edges_on_3_plus_triangles=h["edges_on_3_plus_triangles"],
                    non_manifold_vertices=h["non_manifold_vertices"], closed=h["closed"])
        log.append(step)
        if h["closed"] and h["pieces"] == 1:
            break
    return mesh, log


def square_frame(V, F) -> tuple[np.ndarray, dict]:
    """4x4 rigid transform laying the part square: the smallest box that fits around it becomes
    the axes, longest side along X, shortest along Z, the heavier side down, resting on Z = 0
    and centred on X and Y."""
    import trimesh
    tm = trimesh.Trimesh(V, F, process=False)
    to_box, ext = trimesh.bounds.oriented_bounds(tm)
    order = np.argsort(ext)[::-1]                              # longest first
    R = np.asarray(to_box[:3, :3])[order].copy()               # rows: the box's axes, in scan coordinates
    ext = np.asarray(ext)[order]
    centre = tm.center_mass if tm.is_volume else tm.triangles_center.mean(axis=0)
    mid = (V @ R.T).min(axis=0) / 2 + (V @ R.T).max(axis=0) / 2
    lean = R @ centre - mid                                    # centre of mass, from the box's middle
    if lean[2] > 0:                                            # heavier side down
        R[2] = -R[2]
    if lean[0] > 0:                                            # a fixed X sign: heavier end toward -X
        R[0] = -R[0]
    R[1] = np.cross(R[2], R[0])                                # right-handed by construction
    det = float(np.linalg.det(R))
    if not det > 0.999:
        raise AssertionError(f"part frame is not a rotation (det {det:.6f})")
    P = V @ R.T
    lo, hi = P.min(axis=0), P.max(axis=0)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    info = {"axes_from": "the smallest box that fits around the part",
            "box_mm": ext.round(2).tolist(), "box_volume_cm3": round(float(np.prod(ext)) / 1000, 2),
            "rule": "longest side X, shortest side Z, heavier side down on Z = 0, centred on X and Y",
            "det": round(det, 9)}
    return T, info


def _transform(mesh, T):
    m = type(mesh)(mesh)
    m.transform(T)
    return m


def _distances(scene, pts) -> dict:
    d = scene.compute_distance(np.asarray(pts, dtype=np.float32)).numpy()
    return {"median_mm": round(float(np.median(d)), 4), "p95_mm": round(float(np.percentile(d, 95)), 4),
            "max_mm": round(float(d.max()), 4)}


def _scene(mesh):
    o3d = _o3d()
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return s


def find_solidcraft_cli() -> str | None:
    """SOLIDCRAFT_CLI, else the newest Forgejo build under D:\\Projects\\SolidCraft\\bin, else PATH."""
    env = os.environ.get("SOLIDCRAFT_CLI")
    if env:
        return env if Path(env).is_file() else None
    builds = sorted(Path(r"D:\Projects\SolidCraft\bin").glob("solidcraft-cli-*/solidcraft-cli.exe"),
                    key=lambda p: p.stat().st_mtime)
    if builds:
        return str(builds[-1])
    return shutil.which("solidcraft-cli")


def part_script(part_obj: str, name: str, points: str | None = None, convert: bool = False) -> dict:
    cmds = [{"command": "file.insert_mesh",
             "params": {"path": part_obj, "name": name, "origin": False, "crease_angle_degrees": CREASE_DEG}}]
    if points:
        cmds.append({"command": "pointcloud.insert",
                     "params": {"path": points, "name": f"{name} scanned points", "units": "mm", "up": "z",
                                "center": False}})
    if convert:
        cmds.append({"command": "mesh.convert",
                     "params": {"body": Path(part_obj).stem, "method": "standard", "name": f"{name} solid"}})
    cmds.append({"command": "inspect.measure", "params": {}})
    return {"commands": cmds}


def run_solidcraft(cli: str, script: Path, design: Path, results: Path, timeout=SOLIDCRAFT_TIMEOUT_S) -> dict:
    cmd = [cli, "run", str(script), "--script-relative", "--save", str(design), "--results",
           "--json-out", str(results)]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "seconds": round(time.time() - t0, 1), "error": f"timed out after {timeout} s"}
    out = {"ok": p.returncode == 0, "exit_code": p.returncode, "seconds": round(time.time() - t0, 1)}
    if p.stderr.strip():
        out["stderr"] = p.stderr.strip()[-2000:]
    if design.is_file():
        out["design_mb"] = round(design.stat().st_size / 1e6, 2)
    if results.is_file():
        try:
            res = json.loads(results.read_text(encoding="utf-8"))
        except ValueError:
            res = None
        steps = res if isinstance(res, list) else (res or {}).get("results", [])
        if isinstance(res, dict) and res.get("error"):
            out["error"] = res["error"]
        measured = [s for s in steps if isinstance(s, dict) and "bodies" in s]
        if measured:
            out["bodies"] = [{k: b.get(k) for k in ("name", "closed", "faces", "volume_mm3", "area_mm2",
                                                     "face_types", "bbox")} for b in measured[-1]["bodies"]]
    return out


def prepare_part(result_dir, out=None, part=None, triangles=DEFAULT_TRIANGLES, square=True, force=False,
                 with_points=False, convert=False, run=False, cli=None, source=None, cap_mm=None,
                 log=print) -> dict:
    """Write the design-ready part for a merge folder (``source`` mesh + fused_points.ply + gate.json).

    source: the mesh to start from; default the gate's ``part_source`` (a one-scan project's cleaned scan
    surface) or merged_mesh.ply.
    cap_mm: the longest hole (perimeter, mm) that is closed; default half the part's diagonal, or every
    hole when the gate says ``cap_openings`` (a one-scan project's open underside)."""
    o3d = _o3d()
    t_start = time.time()
    result_dir = Path(result_dir).resolve()
    out = Path(out).resolve() if out else result_dir / "part"
    gate_file = result_dir / "gate.json"
    gate = json.loads(gate_file.read_text()) if gate_file.is_file() else None
    if not force and (gate is None or not (gate.get("pass") or gate.get("prepare_allowed"))):
        why = "no gate.json (run scan_bridge merge or gate --write first)" if gate is None else \
            "the gate failed: " + "; ".join(gate.get("reasons", []))
        raise GateNotPassed(f"not preparing {result_dir}: {why}")
    if not 1_000 <= triangles <= CONVERT_LIMIT:
        raise ValueError(f"triangles must be 1,000 to {CONVERT_LIMIT:,d} (mesh.convert's limit)")
    part = re.sub(r"[^A-Za-z0-9_.-]+", "_", part or result_dir.name)
    out.mkdir(parents=True, exist_ok=True)
    o3d.utility.random.seed(0)

    log(f"== Preparing {part} for CAD in {out}")
    if source is None:
        source = (gate or {}).get("part_source", "merged_mesh.ply")
    if cap_mm is None and (gate or {}).get("cap_openings"):
        cap_mm = float("inf")
    full = o3d.io.read_triangle_mesh(str(result_dir / source))
    if len(full.triangles) == 0:
        raise FileNotFoundError(f"{result_dir / source} has no triangles")
    full.remove_duplicated_vertices()
    tri = np.asarray(full.triangles)
    uses = _edge_uses(tri)
    source = {"file": source, "triangles": int(len(tri)), "open_edges": int((uses == 1).sum()),
              "edges_on_3_plus_triangles": int((uses > 2).sum())}
    log(f"  source: {source['triangles']:,d} triangles, {source['open_edges']} open edges, "
        f"{source['edges_on_3_plus_triangles']} edges on 3+ triangles")
    full_scene = _scene(full)
    diag = float(np.linalg.norm(full.get_max_bound() - full.get_min_bound()))

    work = o3d.geometry.TriangleMesh(full)
    junk = drop_junk(work)
    log(f"  loose pieces dropped: {junk['pieces_dropped']}")
    work, stages = reduce_mesh(work, min(triangles, CONVERT_LIMIT - 1_000))   # hole fills add a few
    log(f"  reduced: {' -> '.join(f'{s:,d}' for s in [source['triangles'], *stages])} triangles")
    area_before = work.get_surface_area()
    work, repair = make_closed(work, hole_mm=0.5 * diag if cap_mm is None else cap_mm)
    area_after = work.get_surface_area()
    capped_pct = round(100 * max(0.0, area_after - area_before) / area_after, 1)
    flat_cap_pct = round(100 * sum(r.get("holes", {}).get("flat_cap_mm2", 0) for r in repair) / area_after, 1)
    uneven_cap_pct = round(100 * sum(r.get("holes", {}).get("uneven_cap_mm2", 0) for r in repair) / area_after, 1)
    h = health(work)
    log(f"  repair: {len(repair)} round(s), {capped_pct}% of the surface capped; closed {h['closed']}, "
        f"{h['pieces']} piece(s), "
        f"{h['open_edges']} open edges, {h['edges_on_3_plus_triangles']} edges on 3+, "
        f"{h['non_manifold_vertices']} bow-tie vertices")

    pcd = o3d.io.read_point_cloud(str(result_dir / "fused_points.ply"))
    work_scene = _scene(work)
    rng = np.random.default_rng(0)
    scan_pts = np.asarray(pcd.points)
    if len(scan_pts) > 200_000:
        scan_pts = scan_pts[rng.choice(len(scan_pts), 200_000, replace=False)]
    deviation = {
        "part_to_full_merge": _distances(full_scene, np.asarray(work.sample_points_uniformly(100_000).points)),
        "full_merge_to_part": _distances(work_scene, np.asarray(full.sample_points_uniformly(100_000).points)),
        "scanned_points_to_part": _distances(work_scene, scan_pts),
    }
    log(f"  scanned points to part: median {deviation['scanned_points_to_part']['median_mm']} mm, "
        f"95% within {deviation['scanned_points_to_part']['p95_mm']} mm")

    if square:
        T, frame_info = square_frame(np.asarray(work.vertices), np.asarray(work.triangles))
    else:
        T, frame_info = np.eye(4), {"axes_from": "the scanner's frame, kept", "det": 1.0}
    work.transform(T)
    pcd.transform(T)
    ext = (work.get_max_bound() - work.get_min_bound()).round(2).tolist()
    log(f"  laid square on {frame_info['axes_from']}: size {ext[0]} x {ext[1]} x {ext[2]} mm")

    base = out / part
    work.compute_vertex_normals()
    work.triangle_normals = o3d.utility.Vector3dVector()
    if not o3d.io.write_triangle_mesh(str(base.with_suffix(".obj")), work, write_vertex_normals=True,
                                      write_vertex_colors=False, write_triangle_uvs=False):
        raise OSError(f"could not write {base.with_suffix('.obj')}")
    work.compute_triangle_normals()
    if not o3d.io.write_triangle_mesh(str(base.with_suffix(".stl")), work):
        raise OSError(f"could not write {base.with_suffix('.stl')}")

    light = pcd.voxel_down_sample(POINTS_VOXEL_MM)
    near = _scene(work).compute_distance(np.asarray(light.points, dtype=np.float32)).numpy() <= POINTS_KEEP_MM
    stray = int((~near).sum())
    light = light.select_by_index(np.flatnonzero(near).tolist())
    if len(light.points) > MAX_POINTS:
        light = light.select_by_index(np.sort(rng.choice(len(light.points), MAX_POINTS, replace=False)).tolist())
    points_file = out / f"{part}_points.ply"
    o3d.io.write_point_cloud(str(points_file), light)
    from .preview import render_preview
    preview = render_preview(np.asarray(work.vertices), np.asarray(work.triangles), np.asarray(light.points),
                             out / f"{part}_preview.png", part)
    log(f"  {preview['no_scan_pct']}% of the part's surface has no scanned point within 1 mm "
        f"(filled or capped); picture: {preview['file']}")

    frame = {"from": "the merge's frame (the reference scan's CrealityScan coordinates), mm",
             "to": "the part frame: longest side along X, shortest along Z, heavier side down on Z = 0, centred on X and Y",
             "matrix_scan_to_part": T.round(9).tolist(), "matrix_part_to_scan": np.linalg.inv(T).round(9).tolist(),
             **frame_info}
    (out / "part_frame.json").write_text(json.dumps(frame, indent=2) + "\n")

    script_file = out / "solidcraft_part.json"
    script = part_script(base.with_suffix(".obj").name, part, points_file.name if with_points else None, convert)
    script_file.write_text(json.dumps(script, indent=2) + "\n")
    design = out / f"{part}.sc"
    results = out / "solidcraft_part_results.json"
    run_cmd = ["solidcraft-cli", "run", str(script_file), "--script-relative", "--save", str(design),
               "--results", "--json-out", str(results)]

    h = health(work)
    manifest = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "result_dir": str(result_dir), "part": part,
        "gate": None if gate is None else {"verdict": gate.get("verdict"), "reasons": gate.get("reasons", [])},
        "forced_past_gate": bool(force and (gate is None or not (gate.get("pass") or gate.get("prepare_allowed")))),
        "source": source, "loose_pieces": junk, "reduction_stages": stages, "repair_rounds": repair,
        "capped_pct": capped_pct, "preview": preview,
        "flat_cap_pct": flat_cap_pct,
        "unscanned_guess_pct": round(max(0.0, preview["no_scan_pct"] - flat_cap_pct), 1),
        "uneven_cap_pct": uneven_cap_pct,
        # caps on a thin shell sit within 1 mm of its scanned walls, so the distance test undercounts them:
        # the larger of the two shares decides
        "needs_rescan": max(preview["no_scan_pct"] - flat_cap_pct, uneven_cap_pct) > RESCAN_NO_SCAN_PCT,
        "part_mesh": {**h, "size_mm": ext, "obj": base.with_suffix(".obj").name, "stl": base.with_suffix(".stl").name,
                      "obj_kb": round(base.with_suffix(".obj").stat().st_size / 1024, 1)},
        "deviation": deviation,
        "frame": "part_frame.json",
        "points": {"file": points_file.name, "count": len(light.points), "voxel_mm": POINTS_VOXEL_MM,
                   "strays_dropped": stray, "kept_within_mm": POINTS_KEEP_MM},
        "script": script_file.name, "design": design.name, "run": run_cmd,
        "solidcraft": None,
    }
    if not h["closed"]:
        log("  ! the part is still not closed; SolidCraft will show it, but mesh.convert will refuse it")
    if flat_cap_pct:
        log(f"  {flat_cap_pct}% of the surface is a flat cap over an opening whose rim lies in one plane "
            f"(where the part sat on the table)")
    manifest["verdict"] = ("rescan" if manifest["needs_rescan"] or not h["closed"]
                           else "check" if uneven_cap_pct > CHECK_UNEVEN_CAP_PCT else "ready")
    if manifest["verdict"] == "check":
        log(f"  ! {uneven_cap_pct}% of the surface is capped over uneven openings (over {CHECK_UNEVEN_CAP_PCT:g}%): "
            f"the part is usable, but look at the orange areas in {preview['file']} before trusting its shape")
    if manifest["verdict"] != "ready" and preview.get("rescan_advice"):
        log(f"  to fill the gaps, rescan it and {preview['rescan_advice']}; add the scan to the same CrealityScan "
            f"project (scan_bridge new picks it up) or merge a new project with merge <this project> --add <new>")
    if manifest["needs_rescan"]:
        log(f"  ! {max(manifest['unscanned_guess_pct'], uneven_cap_pct)}% of this part's surface was never scanned "
            f"and is not a flat cap (over {RESCAN_NO_SCAN_PCT:g}%): its shape and size there are guesses. Use it for rough "
            f"layout only, and rescan the orange areas in {preview['file']}")

    if run:
        exe = cli or find_solidcraft_cli()
        if exe is None:
            manifest["solidcraft"] = {"ok": False, "error": "no solidcraft-cli found (set SOLIDCRAFT_CLI)"}
        else:
            log(f"  running {exe} ...")
            r = run_solidcraft(exe, script_file, design, results)
            r["cli"] = exe
            manifest["solidcraft"] = r
            body = (r.get("bodies") or [{}])[0]
            log(f"  SolidCraft: {'ok' if r['ok'] else 'FAILED'} in {r['seconds']} s, design {r.get('design_mb')} MB, "
                f"closed {body.get('closed')}, volume {body.get('volume_mm3')} mm3"
                + (f" ({r.get('error')})" if r.get("error") else ""))
    manifest["seconds"] = round(time.time() - t_start, 1)
    (out / "prepare.json").write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"  wrote {base.with_suffix('.obj').name}, {base.with_suffix('.stl').name}, {points_file.name}, "
        f"{preview['file']}, "
        f"part_frame.json, {script_file.name}, prepare.json")
    return manifest
