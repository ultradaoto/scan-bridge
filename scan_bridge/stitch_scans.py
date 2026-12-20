#!/usr/bin/env python
"""Align several 3D scans of one object and fuse them into a single mesh.

Typical use with Creality Scan exports (units are millimetres):

    python stitch_scans.py --reference allaround.stl --detail top.stl bottom.stl --out result

The reference scan should see the whole object; it is the anchor that every
other scan is aligned to. Detail scans are the cleaner partial scans (top,
bottom, ...). Wherever a detail scan covers the surface it replaces the
reference; everywhere else the reference fills the gaps. The combined points
are then turned into one watertight mesh with screened Poisson reconstruction.

Pipeline:
  1. load each scan (meshes are resampled to an even point density)
  2. coarse alignment of every detail scan to the reference
     (FPFH feature matching + RANSAC, plus principal-axis guesses; the best
     candidate after ICP wins)
  3. multi-scale point-to-plane ICP with a robust loss; points are only paired
     when their normals agree, so the two faces of a thin wall never get
     matched to each other (plain ICP slides a scan by one wall thickness)
  4. joint refinement of all scans together (pose graph), so top and bottom
     also agree with each other where they overlap at the rim
  5. priority fusion: reference points are dropped where a detail scan covers
     the same surface (normal-aware, so the two faces of a thin wall are kept)
  6. screened Poisson reconstruction -> merged_mesh.stl
  7. report.txt / report.png with alignment errors and final dimensions
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

reg = o3d.pipelines.registration
KD = o3d.geometry.KDTreeSearchParamHybrid
o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)

MESH_EXTS = {".stl", ".obj", ".ply", ".off", ".gltf", ".glb"}
RNG = np.random.default_rng(0)
MIN_NORMAL_DOT = 0.5     # matched points must face within ~60 degrees of each other


def log(msg=""):
    print(msg, flush=True)


class Scan:
    def __init__(self, path, role, priority):
        self.path = Path(path)
        self.name = self.path.stem
        self.role = role
        self.priority = priority
        self.pcd = None        # dense cloud with oriented normals, in the scan's own frame
        self.kind = None       # "mesh" or "points"
        self.T = np.eye(4)     # scan frame -> reference frame
        self.info = {}
        self._levels = {}
        self._arrays = {}
        self._samples = {}
        self._fpfh = {}

    def level(self, voxel):
        """One original point per voxel cell. Normals are kept, not averaged: averaging
        would blend the inside and outside faces of a thin wall into nonsense."""
        key = round(voxel, 6)
        if key not in self._levels:
            pts = np.asarray(self.pcd.points)
            _, first = np.unique(np.floor(pts / voxel).astype(np.int64), axis=0, return_index=True)
            self._levels[key] = self.pcd.select_by_index(np.sort(first).tolist())
        return self._levels[key]

    def arrays(self, voxel):
        """(points, normals, kd-tree) at this level, for use as an ICP target."""
        key = round(voxel, 6)
        if key not in self._arrays:
            c = self.level(voxel)
            p, n = np.asarray(c.points), np.asarray(c.normals)
            self._arrays[key] = (p, n, cKDTree(p))
        return self._arrays[key]

    def sample(self, voxel, n=40_000):
        """At most n random points of this level, for use as an ICP source."""
        key = round(voxel, 6)
        if key not in self._samples:
            p, nrm, _ = self.arrays(voxel)
            pick = RNG.choice(len(p), n, replace=False) if len(p) > n else slice(None)
            self._samples[key] = (p[pick], nrm[pick])
        return self._samples[key]

    def fpfh(self, voxel):
        key = round(voxel, 6)
        if key not in self._fpfh:
            self._fpfh[key] = reg.compute_fpfh_feature(self.level(voxel), KD(radius=voxel * 5, max_nn=100))
        return self._fpfh[key]


# ---------------------------------------------------------------- geometry helpers

def pca_frame(pts):
    """Centre, principal axes (rows, longest first) and extents along them."""
    sub = pts if len(pts) <= 200_000 else pts[RNG.choice(len(pts), 200_000, replace=False)]
    c = sub.mean(axis=0)
    _, _, axes = np.linalg.svd(sub - c, full_matrices=False)
    proj = (pts - c) @ axes.T
    return c, axes, proj.max(axis=0) - proj.min(axis=0)


def surface_stats(pcd):
    """Median point spacing and surface roughness (RMS off local planes), in mm."""
    pts = np.asarray(pcd.points)
    tree = cKDTree(pts)
    idx = RNG.choice(len(pts), min(4000, len(pts)), replace=False)
    d, nb = tree.query(pts[idx], k=16)
    loc = pts[nb] - pts[nb].mean(axis=1, keepdims=True)
    ev = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", loc, loc) / nb.shape[1])
    return float(np.median(d[:, 1])), float(np.sqrt(np.median(ev[:, 0])))


def rotation_angle(Ta, Tb):
    R = Ta[:3, :3].T @ Tb[:3, :3]
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def transformed(pcd, T):
    out = o3d.geometry.PointCloud(pcd)
    out.transform(T)
    return out


def match(p, n, target, dist):
    """For each point, the nearest target point within dist whose normal agrees.
    Returns (index, found-mask). Points with no compatible partner are left out."""
    tp, tn, tree = target
    d, idx = tree.query(p, k=6, distance_upper_bound=dist)
    valid = np.isfinite(d)
    idx = np.where(valid, idx, 0)
    good = valid & (np.einsum("nkj,nj->nk", tn[idx], n) > MIN_NORMAL_DOT)
    first = np.argmax(good, axis=1)
    rows = np.arange(len(p))
    return idx[rows, first], good[rows, first]


def residuals(src, tgt, T, voxel, dist):
    """Point-to-plane residuals of src (moved by T) against tgt, and the found-mask."""
    sp, sn = src.sample(voxel)
    p, n = sp @ T[:3, :3].T + T[:3, 3], sn @ T[:3, :3].T
    target = tgt.arrays(voxel)
    j, ok = match(p, n, target, dist)
    r = np.einsum("ij,ij->i", p[ok] - target[0][j[ok]], target[1][j[ok]])
    return r, ok


def fit_quality(src, tgt, T, voxel, dist):
    """Overlap fraction, rmse of matched points, and a truncated cost (lower is better)
    that rewards both overlap and tightness, used to rank candidate poses."""
    r, ok = residuals(src, tgt, T, voxel, dist)
    cost = (np.minimum(r**2, dist**2).sum() + (~ok).sum() * dist**2) / (len(ok) * dist**2)
    rmse = float(np.sqrt(np.mean(r**2))) if len(r) else float("inf")
    return float(ok.mean()), rmse, float(cost)


# ---------------------------------------------------------------- loading

def clean_mesh(mesh, edge_mm, min_piece):
    """Drop loose pieces smaller than min_piece x the largest, then cut edge_mm off every open
    edge. A scan's open edges were seen edge-on, so they are noisy and often curl into a
    flange. Distance is measured along the surface, so trimming the inside face of a thin
    wall never eats into the outside face 1.5 mm away."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    area0 = mesh.get_surface_area()
    if min_piece > 0:
        clusters, _, areas = (np.asarray(a) for a in mesh.cluster_connected_triangles())
        mesh.remove_triangles_by_mask((areas < min_piece * areas.max())[clusters])
        mesh.remove_unreferenced_vertices()
    if edge_mm > 0:
        V, T = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
        edges, uses = np.unique(np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1),
                                axis=0, return_counts=True)
        rim = np.unique(edges[uses == 1])
        if len(rim):
            n = len(V)
            w = np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1)
            # one virtual source (node n) wired to every rim vertex -> distance to the nearest rim
            rows = np.r_[edges[:, 0], edges[:, 1], np.full(len(rim), n)]
            cols = np.r_[edges[:, 1], edges[:, 0], rim]
            data = np.r_[w, w, np.full(len(rim), 1e-9)]
            graph = coo_matrix((data, (rows, cols)), shape=(n + 1, n + 1)).tocsr()
            dist = dijkstra(graph, indices=n, limit=edge_mm)[:n]
            mesh.remove_vertices_by_mask(dist < edge_mm)
    mesh.remove_unreferenced_vertices()
    return 1 - mesh.get_surface_area() / area0


def load_scan(scan, spacing, max_points, edge_mm=0.0, min_piece=0.0):
    p = scan.path
    if not p.exists():
        sys.exit(f"File not found: {p}")
    mesh = o3d.io.read_triangle_mesh(str(p)) if p.suffix.lower() in MESH_EXTS else None
    if mesh is not None and len(mesh.triangles) > 0:
        mesh.remove_duplicated_vertices()
        mesh.remove_degenerate_triangles()
        mesh.remove_unreferenced_vertices()
        if edge_mm > 0 or min_piece > 0:
            cut = clean_mesh(mesh, edge_mm, min_piece)
            log(f"    trimmed {cut * 100:.1f}% of the surface (ragged edges and loose pieces)")
            scan.info.update(trimmed_fraction=round(cut, 4))
        area = mesh.get_surface_area()
        n = int(np.clip(area / spacing**2, 50_000, max_points))
        pcd = mesh.sample_points_uniformly(number_of_points=n, use_triangle_normal=True)
        scan.kind = "mesh"
        scan.info.update(triangles=len(mesh.triangles), area_mm2=round(area, 1))
    else:
        pcd = o3d.io.read_point_cloud(str(p))
        if len(pcd.points) == 0:
            sys.exit(f"Could not read any geometry from {p}")
        scan.kind = "points"
        if len(pcd.points) > max_points:
            pcd = pcd.random_down_sample(max_points / len(pcd.points))
        if not pcd.has_normals():
            log("    ! file has no normals - estimating them. Export a mesh (STL/OBJ) if you can;")
            log("      guessed normals can flip on thin walls and hurt the merge.")
            pcd = pcd.voxel_down_sample(spacing)
            pcd.estimate_normals(KD(radius=spacing * 6, max_nn=30))
            pcd.orient_normals_consistent_tangent_plane(30)
            pts, nrm = np.asarray(pcd.points), np.asarray(pcd.normals)
            if np.mean(np.einsum("ij,ij->i", pts - pts.mean(axis=0), nrm) > 0) < 0.5:
                pcd.normals = o3d.utility.Vector3dVector(-nrm)
    pcd.normalize_normals()
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=3.0)
    scan.pcd = pcd

    pts = np.asarray(pcd.points)
    _, _, ext = pca_frame(pts)
    sp, rough = surface_stats(pcd)
    scan.info.update(kind=scan.kind, points=len(pts), extents_mm=[round(float(e), 2) for e in ext],
                     spacing_mm=round(sp, 3), roughness_mm=round(rough, 4))
    log(f"    {scan.kind:6s} {len(pts):>9,d} pts   size {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm"
        f"   roughness {rough:.3f} mm")


# ---------------------------------------------------------------- registration

def pca_candidates(src_pts, tgt_pts):
    """Four proper rotations that line up the principal axes (long axis may point either way)."""
    cs, As, _ = pca_frame(src_pts)
    ct, At, _ = pca_frame(tgt_pts)
    out = []
    for sx in (1, -1):
        for sy in (1, -1):
            R = At.T @ np.diag([sx, sy, 1]) @ As
            if np.linalg.det(R) < 0:
                R = At.T @ np.diag([sx, sy, -1]) @ As
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, ct - R @ cs
            out.append(T)
    return out


def ransac_candidates(src, tgt, voxel, trials, seed):
    s, t = src.level(voxel), tgt.level(voxel)
    out = []
    for k in range(trials):
        o3d.utility.random.seed(seed + k)
        r = reg.registration_ransac_based_on_feature_matching(
            s, t, src.fpfh(voxel), tgt.fpfh(voxel), True, voxel * 1.5,
            reg.TransformationEstimationPointToPoint(False), 3,
            [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9),
             reg.CorrespondenceCheckerBasedOnDistance(voxel * 1.5)],
            reg.RANSACConvergenceCriteria(400_000, 0.9995))
        out.append(r.transformation)
    return out


def icp(src, tgt, T, voxel, dist, iters):
    """Robust point-to-plane ICP that only pairs points whose normals agree, so the inside
    and outside faces of a thin wall are never pulled onto each other."""
    sp, sn = src.sample(voxel)
    tp, tn, tree = target = tgt.arrays(voxel)
    for _ in range(iters):
        p, n = sp @ T[:3, :3].T + T[:3, 3], sn @ T[:3, :3].T
        j, ok = match(p, n, target, dist)
        if ok.sum() < 30:
            break
        p, q, m = p[ok], tp[j[ok]], tn[j[ok]]
        r = np.einsum("ij,ij->i", p - q, m)
        w = np.clip(1 - (r / dist) ** 2, 0, None) ** 2                  # Tukey biweight
        c = p.mean(axis=0)
        A = np.c_[np.cross(p - c, m), m]                                # d r / d (rotation, translation)
        Aw = A * w[:, None]
        x = np.linalg.lstsq(Aw.T @ A, -Aw.T @ r, rcond=None)[0]
        dT = np.eye(4)
        dT[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix()
        dT[:3, 3] = c - dT[:3, :3] @ c + x[3:]
        T = dT @ T
        if np.linalg.norm(x[:3]) < 1e-7 and np.linalg.norm(x[3:]) < 1e-5:
            break
    return T


def icp_levels(src, tgt, T, levels):
    for voxel, dist, iters in levels:
        T = icp(src, tgt, T, voxel, dist, iters)
    return T


def information(src, tgt, T, voxel, dist):
    """6x6 information matrix of a pairwise alignment, point-to-plane form: each pair only
    counts along its surface normal, so a thin strip of overlap (e.g. just the rim) does
    not pretend to pin down directions it can slide in."""
    sp, sn = src.sample(voxel)
    target = tgt.arrays(voxel)
    j, ok = match(sp @ T[:3, :3].T + T[:3, 3], sn @ T[:3, :3].T, target, dist)
    q, m = target[0][j[ok]], target[1][j[ok]]
    J = np.c_[np.cross(q, m), m]                     # (rotation, translation), Open3D's ordering
    return J.T @ J


def pick_points(pcd, title):
    log(f"    window '{title}': Shift+click at least 3 distinctive points, then close the window")
    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window(window_name=title, width=1280, height=800)
    vis.add_geometry(pcd)
    vis.run()
    vis.destroy_window()
    return vis.get_picked_points()


def manual_initial(src, tgt, voxel):
    pt = pick_points(tgt.level(voxel), f"REFERENCE: {tgt.name}")
    ps = pick_points(src.level(voxel), f"{src.name}: the SAME points in the SAME order")
    n = min(len(pt), len(ps))
    if n < 3:
        sys.exit("Need at least 3 matching points in each window.")
    corr = o3d.utility.Vector2iVector(np.c_[ps[:n], pt[:n]])
    return reg.TransformationEstimationPointToPoint().compute_transformation(src.level(voxel), tgt.level(voxel), corr)


def register_pair(src, tgt, v, args):
    """Align src onto tgt. Returns transform, overlap, rmse and an ambiguity note."""
    coarse = [(3.0 * v, 6.0 * v, 40), (1.5 * v, 3.0 * v, 40), (v, 1.5 * v, 40)]
    fine = [(0.5 * v, 0.75 * v, 60)]

    if args.manual:
        cands = [manual_initial(src, tgt, v)]
    else:
        cands = ransac_candidates(src, tgt, 2.5 * v, args.trials, args.seed)
        cands += pca_candidates(np.asarray(src.pcd.points), np.asarray(tgt.pcd.points))

    results = []
    for T0 in cands:
        T = icp_levels(src, tgt, T0, coarse)
        results.append((fit_quality(src, tgt, T, v, 1.5 * v)[2], T))
    results.sort(key=lambda x: x[0])
    best_cost, best_T = results[0]

    note = ""
    for cost, T in results[1:]:
        if rotation_angle(best_T, T) > 10 and cost < 1.25 * best_cost + 0.005:
            note = (f"another pose {rotation_angle(best_T, T):.0f} deg away fits almost as well "
                    f"(cost {cost:.3f} vs {best_cost:.3f}) - check report.png, or use --manual")
            break

    T = icp_levels(src, tgt, best_T, fine)
    fit, rmse, _ = fit_quality(src, tgt, T, 0.5 * v, 0.75 * v)
    runner_up = next((c for c, t in results[1:] if rotation_angle(best_T, t) > 10), None)
    return T, fit, rmse, note, best_cost, runner_up


def joint_refine(scans, voxel, dist):
    """Pose-graph optimisation over every overlapping pair (reference stays fixed)."""
    pg = reg.PoseGraph()
    for s in scans:
        pg.nodes.append(reg.PoseGraphNode(s.T))
    edges = []
    for i in range(len(scans)):
        for j in range(i + 1, len(scans)):
            a, b = scans[j], scans[i]                    # j -> i
            T = icp(a, b, np.linalg.inv(b.T) @ a.T, voxel, dist, 60)
            fit, rmse, _ = fit_quality(a, b, T, voxel, dist)
            if fit < 0.05:                               # too little overlap to constrain anything
                continue
            # weight by 1/sigma^2 using this pair's own residual: a clean pair of scans gets more
            # say per point than a pair involving the rougher all-around scan
            info = information(a, b, T, voxel, dist) / max(rmse, 0.01) ** 2
            pg.edges.append(reg.PoseGraphEdge(j, i, T, info, uncertain=False))
            edges.append((a.name, b.name, fit, rmse))
    reg.global_optimization(
        pg, reg.GlobalOptimizationLevenbergMarquardt(), reg.GlobalOptimizationConvergenceCriteria(),
        reg.GlobalOptimizationOption(max_correspondence_distance=dist, edge_prune_threshold=0.25,
                                     preference_loop_closure=1.0, reference_node=0))
    T0inv = np.linalg.inv(pg.nodes[0].pose)
    for s, node in zip(scans, pg.nodes):
        s.T = T0inv @ node.pose
    return edges


# ---------------------------------------------------------------- fusion + meshing

def fuse(scans, voxel, cull_radius, max_from_ref, use_priority, normal_dot=0.6):
    clouds = []
    for s in scans:
        c = transformed(s.pcd, s.T).voxel_down_sample(voxel)
        c.normalize_normals()
        clouds.append((np.asarray(c.points), np.asarray(c.normals)))

    # drop stray bits (turntable, fingers) that only a detail scan saw, far from the reference
    ref_tree = cKDTree(clouds[0][0])
    for k in range(1, len(clouds)):
        d, _ = ref_tree.query(clouds[k][0], distance_upper_bound=max_from_ref)
        keep = np.isfinite(d)
        clouds[k] = (clouds[k][0][keep], clouds[k][1][keep])

    kept_p, kept_n, kept_l, counts = [], [], [], {}
    for level in sorted({s.priority for s in scans}, reverse=True):
        tree = cKDTree(np.vstack(kept_p)) if (use_priority and kept_p) else None
        N = np.vstack(kept_n) if tree is not None else None
        for k, s in enumerate(scans):
            if s.priority != level:
                continue
            pts, nrm = clouds[k]
            if tree is not None:
                d, nb = tree.query(pts, k=8, distance_upper_bound=cull_radius)
                valid = np.isfinite(d)
                dots = np.einsum("nkj,nj->nk", N[np.where(valid, nb, 0)], nrm)
                covered = np.any(valid & (dots > normal_dot), axis=1)
                pts, nrm = pts[~covered], nrm[~covered]
            kept_p.append(pts)
            kept_n.append(nrm)
            kept_l.append(np.full(len(pts), k))
            counts[s.name] = len(pts)

    fused = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack(kept_p)))
    fused.normals = o3d.utility.Vector3dVector(np.vstack(kept_n))
    return fused, np.concatenate(kept_l), counts


def reconstruct(pcd, res, depth, trim):
    ext = float(np.max(pcd.get_max_bound() - pcd.get_min_bound()))
    if not depth:
        depth = int(np.clip(np.ceil(np.log2(1.1 * ext / res)), 8, 12))
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth, scale=1.1)
    dens = np.asarray(dens)
    if trim > 0:
        mesh.remove_vertices_by_mask(dens < np.quantile(dens, trim))
    clusters, n_tris, _ = mesh.cluster_connected_triangles()
    clusters, n_tris = np.asarray(clusters), np.asarray(n_tris)
    if len(n_tris) > 1:
        mesh.remove_triangles_by_mask(clusters != int(np.argmax(n_tris)))
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh, depth, 1.1 * ext / 2**depth


# ---------------------------------------------------------------- reporting

def render_view(Q, N, rgb, u_ax, v_ax, d_ax, sign, px):
    """Tiny z-buffer: shaded image of the vertices nearest the viewer, looking along -sign*d_ax."""
    u, v = Q[:, u_ax], sign * Q[:, v_ax] if d_ax == 2 else Q[:, v_ax]
    iu = np.floor((u - u.min()) / px).astype(int)
    iv = np.floor((v - v.min()) / px).astype(int)
    order = np.argsort(-sign * Q[:, d_ax])                     # nearest first
    _, first = np.unique(iv[order] * (iu.max() + 1) + iu[order], return_index=True)
    sel = order[first]
    img = np.ones((iv.max() + 1, iu.max() + 1, 3))
    shade = 0.35 + 0.65 * np.abs(N[sel, d_ax])
    img[iv[sel], iu[sel]] = rgb[sel] * shade[:, None]
    return img, [u.min(), u.max(), v.min(), v.max()]


def report_png(path, mesh, fused, labels, scans, devs, support):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    V, N = np.asarray(mesh.vertices), np.asarray(mesh.vertex_normals)
    c, axes, ext = pca_frame(V)
    Q, N = (V - c) @ axes.T, N @ axes.T
    _, idx = cKDTree(np.asarray(fused.points)).query(V)
    colors = plt.cm.tab10(np.arange(len(scans)))[:, :3]
    rgb = colors[labels[idx]]
    rgb[support > 1.0] = (0.15, 0.15, 0.15)                    # surface Poisson had to invent
    px = max(ext[0] / 900, 0.1)

    fig = plt.figure(figsize=(15, 10.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.25])
    views = [(gs[0, :], (0, 1, 2, 1), "Side A"), (gs[1, :], (0, 1, 2, -1), "Side B (flipped over)")]
    for spec, (u_ax, v_ax, d_ax, sign), title in views:
        ax = fig.add_subplot(spec)
        img, extent = render_view(Q, N, rgb, u_ax, v_ax, d_ax, sign, px)
        ax.imshow(img, origin="lower", extent=extent, interpolation="nearest")
        ax.set_title(f"{title}: colour = which scan the surface came from, dark grey = filled in (no scan data)")
        ax.set_xlabel("mm")
    legend = [Patch(color=colors[k], label=s.name) for k, s in enumerate(scans)]
    legend.append(Patch(color=(0.15, 0.15, 0.15), label="filled in"))
    fig.axes[0].legend(handles=legend, loc="upper right", fontsize=8)

    ax = fig.add_subplot(gs[2, 0])
    img, extent = render_view(Q, N, rgb, 0, 2, 1, 1, px)
    ax.imshow(img, origin="lower", extent=extent, interpolation="nearest", aspect=4)
    ax.set_title(f"Side profile (height x4) - size {ext[0]:.2f} x {ext[1]:.2f} x {ext[2]:.2f} mm")
    ax.set_xlabel("mm")

    ax = fig.add_subplot(gs[2, 1])
    for k, (name, d) in enumerate(devs.items(), start=1):
        ax.hist(np.clip(d, -1, 1), bins=120, range=(-1, 1), histtype="step", lw=1.5, color=colors[k],
                label=f"{name}: median |d| {np.median(np.abs(d)):.3f} mm")
    ax.set_title("Detail scans vs reference after alignment (signed distance)")
    ax.set_xlabel("mm")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", "-r", help="scan that sees the whole object (the anchor)")
    ap.add_argument("--detail", "-d", nargs="+", default=[], help="cleaner partial scans, e.g. top bottom")
    ap.add_argument("--out", "-o", default="stitched", help="output folder")
    ap.add_argument("--res", type=float, default=0.3, help="output mesh detail in mm (default 0.3)")
    ap.add_argument("--voxel", type=float, default=0, help="registration voxel in mm (default: auto)")
    ap.add_argument("--depth", type=int, default=0, help="Poisson octree depth (default: from --res)")
    ap.add_argument("--trim", type=float, default=0.0,
                    help="remove this fraction of lowest-density surface, e.g. 0.02 (leaves holes open "
                         "instead of bridging them; result is no longer watertight)")
    ap.add_argument("--cull", type=float, default=1.0,
                    help="reference points within this many mm of a detail-scan point are replaced")
    ap.add_argument("--max-from-ref", type=float, default=4.0,
                    help="detail-scan points farther than this from the reference are dropped as junk")
    ap.add_argument("--no-priority", action="store_true", help="just pool all points (no replacement)")
    ap.add_argument("--no-joint", action="store_true", help="skip the joint pose-graph refinement")
    ap.add_argument("--manual", action="store_true", help="pick 3+ matching points by hand for coarse alignment")
    ap.add_argument("--trials", type=int, default=4, help="RANSAC restarts per scan")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-points", type=int, default=1_500_000)
    ap.add_argument("--trim-edges", type=float, default=0.0, metavar="MM",
                    help="cut this many mm off each mesh scan's open edges (removes flanging), e.g. 1.5")
    ap.add_argument("--min-piece", type=float, default=0.0,
                    help="drop loose pieces smaller than this fraction of a scan's largest piece, e.g. 0.01")
    ap.add_argument("--expect", type=float, nargs=3, metavar=("L", "W", "T"),
                    help="caliper measurements in mm to compare against")
    ap.add_argument("--light", type=int, default=300_000,
                    help="triangle count of the lighter CAD-friendly copy (0 = don't write one)")
    args = ap.parse_args()
    o3d.utility.random.seed(args.seed)               # same input -> same output

    files = ([args.reference] if args.reference else []) + args.detail
    if len(files) < 2:
        ap.error("give at least two scans (--reference and one or more --detail)")
    scans = [Scan(files[0], "reference", 1 if args.reference else 2)]
    scans += [Scan(f, "detail", 2) for f in files[1:]]
    if len({s.name for s in scans}) < len(scans):
        for k, s in enumerate(scans):
            s.name = f"{k}_{s.name}"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lines = []

    def say(msg=""):
        log(msg)
        lines.append(msg)

    say("== Loading scans")
    for s in scans:
        say(f"  {s.role:9s} {s.path}")
        load_scan(s, spacing=min(0.2, args.res * 0.7), max_points=args.max_points,
                  edge_mm=args.trim_edges, min_piece=args.min_piece)
        i = s.info
        lines.append(f"    {i['kind']}, {i['points']:,} points, size {' x '.join(f'{e:.1f}' for e in i['extents_mm'])} mm, "
                     f"spacing {i['spacing_mm']} mm, roughness {i['roughness_mm']} mm")

    ref = scans[0]
    diag = float(np.linalg.norm(ref.pcd.get_max_bound() - ref.pcd.get_min_bound()))
    v = args.voxel or float(np.clip(diag / 300, 0.3, 3.0))
    say(f"\n== Aligning to '{ref.name}' (registration voxel {v:.2f} mm)")
    for s in scans[1:]:
        s.T, fit, rmse, note, cost, runner_up = register_pair(s, ref, v, args)
        s.info.update(fitness=round(fit, 4), rmse_mm=round(rmse, 4), pose_cost=round(cost, 4),
                      next_best_pose_cost=None if runner_up is None else round(runner_up, 4))
        margin = "" if runner_up is None else f"   (best pose cost {cost:.3f}, next-best different pose {runner_up:.3f})"
        say(f"  {s.name:20s} overlap {fit * 100:5.1f}%   rmse {rmse:.3f} mm{margin}")
        if note:
            say(f"    ! {note}")

    if not args.no_joint and len(scans) > 2:
        say("\n== Joint refinement (all overlapping pairs)")
        pairwise = [s.T.copy() for s in scans]

        def medians():
            return [float(np.median(np.abs(residuals(s, ref, s.T, args.res, 3.0)[0]))) for s in scans[1:]]

        before = medians()
        for a, b, fit, rmse in joint_refine(scans, 0.5 * v, 0.75 * v):
            say(f"  {a} <-> {b}: overlap {fit * 100:.1f}%, rmse {rmse:.3f} mm")
        after = medians()
        # a bad link between two detail scans (e.g. a thin overlap that slid) can drag a scan off
        # a fit that was already good; in that case the pairwise result is the better answer
        if max(a - b for a, b in zip(after, before)) > max(0.05, 0.5 * max(before)):
            for s, T in zip(scans, pairwise):
                s.T = T
            say("  ! joint refinement pulled a scan off the reference (median distance "
                + ", ".join(f"{s.name} {b:.3f} -> {a:.3f}" for s, b, a in zip(scans[1:], before, after))
                + " mm); keeping the pairwise alignment")

    say("\n== Agreement with the reference after alignment")
    devs = {}
    for s in scans[1:]:
        d, ok = residuals(s, ref, s.T, args.res, 3.0)
        frac = ok.mean()
        devs[s.name] = d
        s.info.update(dev_median_mm=round(float(np.median(np.abs(d))), 4),
                      dev_p95_mm=round(float(np.percentile(np.abs(d), 95)), 4))
        say(f"  {s.name:20s} median {np.median(np.abs(d)):.3f} mm   95% within {np.percentile(np.abs(d), 95):.3f} mm"
            f"   ({frac * 100:.0f}% of points near the reference)")

    say("\n== Fusing points")
    fused, labels, counts = fuse(scans, args.res, args.cull, args.max_from_ref, not args.no_priority)
    for name, n in counts.items():
        say(f"  {name:20s} {n:>9,d} points used")

    say("\n== Poisson surface reconstruction")
    mesh, depth, cell = reconstruct(fused, args.res, args.depth, args.trim)
    V, tri = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    support, _ = cKDTree(np.asarray(fused.points)).query(V)
    areas = 0.5 * np.linalg.norm(np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]]), axis=1)
    filled = float(areas[support[tri].max(axis=1) > 1.0].sum() / areas.sum())
    edges = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    _, uses = np.unique(edges, axis=0, return_counts=True)
    open_edges = int((uses == 1).sum())
    _, _, ext = pca_frame(V)
    _, _, fused_ext = pca_frame(np.asarray(fused.points))
    say(f"  depth {depth} (cell {cell:.2f} mm), {len(tri):,} triangles, "
        f"{'closed (no holes)' if open_edges == 0 else f'{open_edges} open edges'}")
    say(f"  {filled * 100:.1f}% of the surface is more than 1 mm from any scanned point (bridged gaps)")
    say(f"  size {ext[0]:.2f} x {ext[1]:.2f} x {ext[2]:.2f} mm  "
        f"({ext[0] / 25.4:.3f} x {ext[1] / 25.4:.3f} x {ext[2] / 25.4:.3f} in)")
    if open_edges == 0:
        vol = np.einsum("ij,ij->i", V[tri[:, 0]], np.cross(V[tri[:, 1]], V[tri[:, 2]])).sum() / 6
        say(f"  volume {vol / 1000:.2f} cm^3")
    if np.any(ext > fused_ext + 3.0) or filled > 0.25:
        say("  ! the surface ballooned past the scanned points: the scans disagree about which side is")
        say("    inside, which almost always means one scan is misaligned. Check report.png and the")
        say("    agreement numbers above; try --manual for the scan that looks off.")
    if args.expect:
        e = sorted(args.expect, reverse=True)
        say("  vs calipers: " + ", ".join(f"{m:.2f} vs {x:.2f} ({m - x:+.2f})" for m, x in zip(ext, e)))

    say("\n== Writing results")
    mesh.compute_triangle_normals()
    o3d.io.write_triangle_mesh(str(out / "merged_mesh.stl"), mesh)
    o3d.io.write_triangle_mesh(str(out / "merged_mesh.ply"), mesh)
    o3d.io.write_point_cloud(str(out / "fused_points.ply"), fused)
    for s in scans:
        o3d.io.write_point_cloud(str(out / f"aligned_{s.name}.ply"), transformed(s.level(args.res), s.T))
    json.dump({s.name: {"file": str(s.path), "role": s.role, "matrix_to_reference": s.T.tolist(), **s.info}
               for s in scans}, open(out / "transforms.json", "w"), indent=2)
    report_png(out / "report.png", mesh, fused, labels, scans, devs, support)
    say(f"  {out / 'merged_mesh.stl'}  (also .ply), fused_points.ply, aligned_*.ply, transforms.json, report.png")
    if args.light and len(mesh.triangles) > args.light:
        light = mesh.simplify_quadric_decimation(args.light)
        light.compute_triangle_normals()
        o3d.io.write_triangle_mesh(str(out / "merged_mesh_light.stl"), light)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        d = scene.compute_distance(np.asarray(light.sample_points_uniformly(100_000).points, np.float32)).numpy()
        say(f"  merged_mesh_light.stl: {len(light.triangles):,} triangles (for CAD), "
            f"95% within {np.percentile(d, 95):.3f} mm of the full mesh")
    say(f"\nDone in {time.time() - t0:.0f} s")
    (out / "report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
