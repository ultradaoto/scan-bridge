"""The quality gate: decide from a merge's own report whether it may go on to CAD.

A merge folder written by ``stitch_scans.py`` holds ``report.txt`` and
``transforms.json``. The gate reads both and checks:

* every transform is right-handed (det(R) > 0) and rigid: a mirrored pose
  passes every symmetric check on a near-symmetric part, so it is refused here;
* each detail scan sits within 0.15 mm median of the reference;
* under 3 % of the surface was filled in by Poisson (no scan point within 1 mm);
* the surface is closed;
* stitch_scans did not warn that the surface ballooned past the points;
* optionally, the merge matches an earlier one within 0.02 mm median.

The verdict and every reason are written to ``gate.json``.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LIMITS = {
    "max_detail_median_mm": 0.15,
    "max_filled_pct": 3.0,
    "require_closed": True,
    "forbid_ballooned": True,
    "max_det_error": 1e-3,
    "max_previous_median_mm": 0.02,
}

_NUM = r"([\d,]+(?:\.\d+)?)"


def _f(text: str) -> float:
    return float(text.replace(",", ""))


def parse_report(text: str) -> dict:
    """Pull the numbers the gate needs out of stitch_scans' report.txt."""
    r: dict = {"alignment": {}, "agreement": {}, "fused_points": {}, "warnings": [], "ballooned": False}
    section = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("== "):
            section = s[3:].split(" (")[0].strip().lower()
            continue
        if not s:
            continue
        if s.startswith("!"):
            r["warnings"].append(s.lstrip("! ").strip())
            if "ballooned" in s:
                r["ballooned"] = True
            continue
        if section and section.startswith("aligning"):
            m = re.match(r"(\S+)\s+overlap\s+" + _NUM + r"%\s+rmse\s+" + _NUM + " mm", s)
            if m:
                r["alignment"][m.group(1)] = {"overlap_pct": _f(m.group(2)), "rmse_mm": _f(m.group(3))}
        elif section and section.startswith("agreement"):
            m = re.match(r"(\S+)\s+median\s+" + _NUM + r" mm\s+95% within\s+" + _NUM + r" mm\s+\((\d+)% of points", s)
            if m:
                r["agreement"][m.group(1)] = {"median_mm": _f(m.group(2)), "p95_mm": _f(m.group(3)),
                                              "near_reference_pct": int(m.group(4))}
        elif section and section.startswith("fusing"):
            m = re.match(r"(\S+)\s+" + _NUM + r" points used", s)
            if m:
                r["fused_points"][m.group(1)] = int(_f(m.group(2)))
        elif section and section.startswith("poisson"):
            m = re.match(r"depth (\d+) \(cell " + _NUM + r" mm\), " + _NUM + r" triangles, (.*)$", s)
            if m:
                r["depth"], r["cell_mm"], r["triangles"] = int(m.group(1)), _f(m.group(2)), int(_f(m.group(3)))
                rest = m.group(4)
                if rest.startswith("closed"):
                    r["closed"], r["open_edges"] = True, 0
                else:
                    m2 = re.match(_NUM + " open edges", rest)
                    r["closed"] = False
                    r["open_edges"] = int(_f(m2.group(1))) if m2 else None
                continue
            m = re.match(_NUM + r"% of the surface is more than 1 mm from any scanned point", s)
            if m:
                r["filled_pct"] = _f(m.group(1))
                continue
            m = re.match(r"size " + _NUM + " x " + _NUM + " x " + _NUM + " mm", s)
            if m:
                r["size_mm"] = [_f(m.group(k)) for k in (1, 2, 3)]
                continue
            m = re.match(r"volume " + _NUM + r" cm\^3", s)
            if m:
                r["volume_cm3"] = _f(m.group(1))
                continue
            m = re.match(r"vs calipers: (.*)$", s)
            if m:
                r["vs_calipers"] = m.group(1)
        m = re.match(r"Done in " + _NUM + " s", s)
        if m:
            r["seconds"] = _f(m.group(1))
    return r


def pose_problems(T) -> list[str]:
    """Why a 4x4 (or 3x4) matrix is not a proper rigid pose; empty when it is one."""
    T = np.asarray(T, dtype=float)
    if T.shape not in ((4, 4), (3, 4)) or not np.all(np.isfinite(T)):
        return [f"not a finite 4x4 matrix (shape {T.shape})"]
    R = T[:3, :3]
    det = float(np.linalg.det(R))
    out = []
    if det <= 0:
        out.append(f"mirror image: det(R) = {det:+.4f} (a reflection, not a rotation)")
    elif abs(det - 1) > LIMITS["max_det_error"]:
        out.append(f"not rigid: det(R) = {det:.4f}, expected 1")
    ortho = float(np.abs(R.T @ R - np.eye(3)).max())
    if ortho > LIMITS["max_det_error"] and det > 0:
        out.append(f"not a rotation: |R^T R - I| = {ortho:.2e}")
    if T.shape == (4, 4) and not np.allclose(T[3], [0, 0, 0, 1], atol=1e-9):
        out.append(f"last row is {T[3].tolist()}, expected [0, 0, 0, 1]")
    return out


def _check(checks, name, ok, detail, **extra):
    checks.append({"check": name, "pass": bool(ok), "detail": detail, **extra})


def evaluate(result_dir, expected_scans=None, previous=None, previous_tolerance=None) -> dict:
    """Gate a merge folder. ``previous`` is an optional dict from ``compare.mesh_distance``."""
    result_dir = Path(result_dir)
    checks: list[dict] = []
    gate: dict = {"result_dir": str(result_dir), "limits": dict(LIMITS),
                  "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    report_path = result_dir / "report.txt"
    transforms_path = result_dir / "transforms.json"
    report = parse_report(report_path.read_text(errors="replace")) if report_path.is_file() else None
    transforms = json.loads(transforms_path.read_text()) if transforms_path.is_file() else None
    _check(checks, "report_present", report is not None,
           "report.txt found" if report is not None else "report.txt missing: the merge did not finish")
    _check(checks, "transforms_present", transforms is not None,
           "transforms.json found" if transforms is not None else "transforms.json missing: the merge did not finish")

    scans = []
    if transforms is not None:
        for name, info in transforms.items():
            T = np.asarray(info.get("matrix_to_reference"), dtype=float)
            problems = pose_problems(T)
            det = float(np.linalg.det(T[:3, :3])) if T.shape[0] >= 3 and T.shape[1] >= 3 else None
            scans.append({"name": name, "role": info.get("role"), "file": info.get("file"), "det": det,
                          "pose_problems": problems, "median_mm": info.get("dev_median_mm"),
                          "p95_mm": info.get("dev_p95_mm"), "overlap": info.get("fitness"),
                          "rmse_mm": info.get("rmse_mm")})
            _check(checks, f"right_handed:{name}", not problems,
                   f"{name}: det(R) = {det:+.4f}" + (f"; {'; '.join(problems)}" if problems else ""), det=det)
        if expected_scans is not None:
            missing = sorted(set(expected_scans) - set(transforms))
            _check(checks, "all_scans_aligned", not missing,
                   "every input scan has a transform" if not missing else f"no transform for {', '.join(missing)}")

    for s in scans:
        if s["role"] != "detail":
            continue
        med = s["median_mm"]
        if med is None and report is not None:
            med = report["agreement"].get(s["name"], {}).get("median_mm")
        lim = LIMITS["max_detail_median_mm"]
        _check(checks, f"median:{s['name']}", med is not None and med <= lim,
               f"{s['name']}: median {med:.3f} mm from the reference (limit {lim} mm)" if med is not None
               else f"{s['name']}: no agreement figure in the report", value=med, limit=lim)

    if report is not None:
        filled = report.get("filled_pct")
        lim = LIMITS["max_filled_pct"]
        _check(checks, "filled", filled is not None and filled < lim,
               f"{filled}% of the surface filled in (limit under {lim}%)" if filled is not None
               else "no filled-in figure in the report", value=filled, limit=lim)
        closed = report.get("closed")
        _check(checks, "closed", closed is True,
               "closed (no holes)" if closed else
               (f"{report.get('open_edges')} open edges" if closed is False else "no closed/open figure in the report"))
        _check(checks, "not_ballooned", not report["ballooned"],
               "no ballooning warning" if not report["ballooned"]
               else "stitch_scans warned the surface ballooned past the scanned points (a scan is likely misaligned)")

    if previous is not None:
        lim = previous_tolerance if previous_tolerance is not None else LIMITS["max_previous_median_mm"]
        med = previous["median_mm"]
        _check(checks, "matches_previous", med <= lim,
               f"median {med:.4f} mm from {previous['other']} (limit {lim} mm)", value=med, limit=lim)

    failed = [c for c in checks if not c["pass"]]
    gate.update({
        "verdict": "pass" if not failed else "fail",
        "pass": not failed,
        "reasons": [c["detail"] for c in failed],
        "checks": checks,
        "scans": scans,
        "merge": None if report is None else {k: report.get(k) for k in
                                              ("triangles", "closed", "open_edges", "filled_pct", "size_mm",
                                               "volume_cm3", "depth", "cell_mm", "seconds")},
        "warnings": [] if report is None else report["warnings"],
    })
    if previous is not None:
        gate["previous"] = previous
    return gate


def refusal(reasons, **context) -> dict:
    """A gate verdict for a merge that was refused before it ran."""
    return {"verdict": "fail", "pass": False, "refused_before_merge": True, "reasons": list(reasons),
            "checks": [{"check": "preflight", "pass": False, "detail": r} for r in reasons],
            "limits": dict(LIMITS), "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **context}


def write_gate(result_dir, gate: dict) -> Path:
    path = Path(result_dir) / "gate.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(gate, indent=2) + "\n")
    return path


def format_gate(gate: dict) -> str:
    lines = [f"Gate: {gate['verdict'].upper()}"]
    for c in gate.get("checks", []):
        lines.append(f"  [{'ok' if c['pass'] else 'FAIL'}] {c['detail']}")
    for w in gate.get("warnings", []):
        lines.append(f"  note: {w}" if gate.get("single_scan") or "Poisson surface failed" in w
                     else f"  note from stitch_scans: {w}")
    return "\n".join(lines)
