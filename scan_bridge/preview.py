"""A picture of the prepared part, so a new scan can be checked without opening a CAD program.

Three views (from above, from below, from the front) of the part in its own frame. Surface with no
scanned point within 1 mm (Poisson fill, or a capped opening) is orange; scanned surface is grey.
"""

from __future__ import annotations

import numpy as np

NO_SCAN_MM = 1.0
VIEWS = (("from above", 30, -60), ("from below", -30, -60), ("front", 0, -90))
SIDES = {"-Z": "the underside (-Z, the side it rests on)", "+Z": "the top (+Z)", "+X": "the +X end",
         "-X": "the -X end", "+Y": "the +Y side", "-Y": "the -Y side"}
ADVICE_MIN_PCT = 10.0            # sides with at least this share of the missing surface are named


def missing_by_side(n, area, unscanned) -> dict:
    """Share of the unscanned surface (%) facing each side of the part frame, largest first."""
    if not unscanned.any():
        return {}
    axis = np.argmax(np.abs(n), axis=1)
    sign = np.sign(n[np.arange(len(n)), axis])
    total = area[unscanned].sum()
    out = {}
    for k, name in enumerate("XYZ"):
        for sg, label in ((1, "+"), (-1, "-")):
            m = unscanned & (axis == k) & (sign == sg)
            if m.any():
                out[label + name] = round(100 * float(area[m].sum() / total), 1)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def rescan_advice(sides: dict) -> str:
    named = [f"{SIDES[s]} {pct:g}%" for s, pct in sides.items() if pct >= ADVICE_MIN_PCT]
    return ("show the scanner " + ", ".join(named)) if named else ""


def no_scan_mask(V, F, points, limit=NO_SCAN_MM):
    """True for triangles whose centre has no scanned point within limit."""
    from scipy.spatial import cKDTree
    d, _ = cKDTree(points).query(V[F].mean(axis=1), distance_upper_bound=limit)
    return ~np.isfinite(d)


def render_preview(V, F, points, path, title) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    tris = V[F]
    cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    n = cr / np.maximum(2 * area, 1e-30)[:, None]
    unscanned = no_scan_mask(V, F, points)
    share = float(area[unscanned].sum() / area.sum())
    sides = missing_by_side(n, area, unscanned)
    advice = rescan_advice(sides) if share > 0.02 else ""
    base = np.where(unscanned[:, None], [[0.95, 0.55, 0.15]], [[0.78, 0.80, 0.84]])
    ext = np.ptp(V, axis=0)

    fig = plt.figure(figsize=(16, 6.2))
    for k, (label, elev, azim) in enumerate(VIEWS):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        e, a = np.radians(elev), np.radians(azim)
        cam = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        light = cam + np.array([0.0, 0.0, 0.6 if elev >= 0 else -0.6])
        light /= np.linalg.norm(light)
        shade = 0.30 + 0.70 * np.clip(n @ light, 0, 1)
        pc = Poly3DCollection(tris, facecolors=np.clip(base * shade[:, None], 0, 1), edgecolors="none")
        ax.add_collection3d(pc)
        lo, hi = V.min(axis=0), V.max(axis=0)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(np.maximum(ext, 1e-3))
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(label)
        ax.set_xlabel("X mm")
        ax.set_ylabel("Y mm")
        ax.set_zlabel("Z mm")
        ax.tick_params(labelsize=7)
    fig.legend(handles=[Patch(color=(0.78, 0.80, 0.84), label="scanned"),
                        Patch(color=(0.95, 0.55, 0.15),
                              label=f"no scan within {NO_SCAN_MM:g} mm: filled or capped ({share * 100:.1f}%)")],
               loc="lower center", ncol=2)
    fig.suptitle(f"{title}   {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm, {len(F):,d} triangles"
                 + (f"\nTo fill the orange: {advice}" if advice else ""))
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return {"file": path.name, "no_scan_pct": round(100 * share, 1), "missing_by_side": sides,
            "rescan_advice": advice}
