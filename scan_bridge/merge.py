"""Merge a CrealityScan project's fused scans with the existing stitch_scans.py, then gate it.

``stitch_scans.py`` is not rewritten or imported here: it runs as it always
has, in the merge venv, with the recipe flags that gave the clean lid and case
merges. The bridge only

1. reads the project's session list and copies each ``Fused.ply`` out of the
   CrealityScan folder (``inputs/scanN.ply``, N = the session's place in
   project.obp), so CrealityScan's files are never written or locked;
2. refuses a hand-made start pose that is not a proper rotation before
   anything runs (a mirrored pose survives ICP and every symmetric check);
3. runs the merge, logging to ``run.log``;
4. gates the result (``gate.json``), see ``gate.py``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .gate import evaluate, pose_problems, refusal, write_gate

RECIPE = ("--res", "0.2", "--trim-edges", "1.5", "--min-piece", "0.01")
STALE = ("report.txt", "transforms.json", "gate.json", "trimmed_merge.ply")


def home_dir() -> Path:
    """The folder holding stitch_scans.py and its .venv (the parent of this repo by default)."""
    env = os.environ.get("SCAN_BRIDGE_HOME")
    return Path(env) if env else Path(__file__).resolve().parents[2]


def merge_tools(home=None) -> dict:
    home = Path(home) if home else home_dir()
    bundled = Path(__file__).resolve().parent
    venv_py = home / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    py = venv_py if venv_py.is_file() else Path(sys.executable)
    stitch = home / "stitch_scans.py"
    if not stitch.is_file():
        stitch = bundled / "stitch_scans.py"
    stitch_pose = home / "stitch_with_pose.py"
    if not stitch_pose.is_file():
        stitch_pose = bundled / "stitch_with_pose.py"
    tools = {"home": home, "python": py, "stitch": stitch, "stitch_with_pose": stitch_pose}
    missing = [str(v) for k, v in tools.items() if k != "home" and not v.exists()]
    if missing:
        raise FileNotFoundError("merge tools not found: " + ", ".join(missing)
                                + " (set SCAN_BRIDGE_HOME to the folder with stitch_scans.py and .venv)")
    return tools


def load_pose(path) -> np.ndarray:
    T = np.asarray(np.load(path, allow_pickle=False), dtype=float)
    if T.shape == (3, 4):
        T = np.vstack([T, [0, 0, 0, 1]])
    return T


def _copy_if_changed(src: Path, dst: Path):
    if dst.is_file():
        a, b = src.stat(), dst.stat()
        if a.st_size == b.st_size and int(a.st_mtime) == int(b.st_mtime):
            return False
    shutil.copy2(src, dst)
    return True


def _tail(name: str) -> str:
    from .projects import STAMP
    m = STAMP.match(name)
    return (m.group(1) if m else name)[-6:]


def stage_inputs(project, reference_index, out: Path, log=print, add=(), strip=True, supports=None,
                 leave_out=()) -> list[dict]:
    """Copy every Fused.ply into out/inputs/raw, reference first, and record where each came from; the
    copy the merge reads, out/inputs/<stem>.ply, has the platform the part stood on cut away (base.py).

    ``add``: more projects (rescans of the same part saved as projects of their own); their scans join
    as detail scans, named ``p<last 6 digits of the time stamp>_scanN`` so they never collide with the
    main project's.

    ``supports``: {session number: mm} of the main project; that scan also loses everything less than mm
    above its platform (the support the part was propped on)."""
    from .base import VERSION as PLATFORM_VERSION, strip_platform
    supports = {int(k): float(v) for k, v in (supports or {}).items()}
    folder = out / "inputs"
    (folder / "raw").mkdir(parents=True, exist_ok=True)
    fused = sorted((s for s in project.fused_sessions if s.index not in set(leave_out)),
                   key=lambda s: (s.index != reference_index, s.index))
    entries = [(project, s, f"scan{s.index}") for s in fused]
    entries += [(p, s, f"p{_tail(p.name)}_scan{s.index}") for p in add for s in p.fused_sessions]
    staged = []
    for p, s, stem in entries:
        raw, dst = folder / "raw" / f"{stem}.ply", folder / f"{stem}.ply"
        note = folder / "raw" / f"{stem}.platform.json"
        copied = _copy_if_changed(s.fused, raw)
        support = supports.get(s.index) if p is project else None
        log(f"  {'copied' if copied else 'reusing'} {p.name} session {s.index} {s.id} -> {dst.name}")
        if not strip:
            shutil.copy2(raw, dst)
            platform = {"removed": False, "reason": "not checked (strip=False)"}
        elif (copied or not dst.is_file() or not note.is_file()
              or json.loads(note.read_text()).get("version") != PLATFORM_VERSION
              or json.loads(note.read_text()).get("support_cut_mm") != support):
            platform = strip_platform(raw, dst, log=log, name=stem, support_mm=support)
            note.write_text(json.dumps(platform, indent=2) + "\n")
        else:
            platform = json.loads(note.read_text())
            if platform.get("removed"):
                log(f"  {stem}: platform already cut away")
        main_ref = p is project and s.index == reference_index
        staged.append({"name": dst.stem, "file": str(dst), "role": "reference" if main_ref else "detail",
                       "project": p.name, "session_index": s.index, "session_id": s.id, "source": str(s.fused),
                       "bytes": s.fused.stat().st_size, "triangles": s.fused_header.faces if s.fused_header else None,
                       "platform_removed": bool(platform.get("removed")), "platform": platform})
    (folder / "inputs.json").write_text(json.dumps({"project": project.name, "added_projects": [p.name for p in add],
                                                    "scans": staged}, indent=2) + "\n")
    return staged


def merge_project(project, out, reference=1, start_pose=None, stitch_args=(), compare_to=None,
                  compare_tolerance=None, home=None, dry_run=False, add=(), log=print, supports=None,
                  leave_out=()) -> dict:
    """Run the recipe merge on a project (plus the scans of any ``add`` projects) and return the gate
    verdict (also written to out/gate.json). If only the Poisson surface failed, the fallback cuts the
    merge back to the scanned surface (fallback.py)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in STALE:                       # never gate a crashed run on an earlier run's files
        (out / name).unlink(missing_ok=True)
    context = {"project": project.name, "project_dir": str(project.dir), "reference_session": reference,
               "added_projects": [p.name for p in add],
               "supports": {str(k): float(v) for k, v in (supports or {}).items()},
               "left_out": sorted(int(n) for n in leave_out)}

    fused = [s for s in project.fused_sessions if s.index not in set(leave_out)] \
        + [s for p in add for s in p.fused_sessions]
    reasons = []
    if reference in set(leave_out):
        reasons.append(f"the reference scan (session {reference}) is also left out")
    if not fused:
        reasons.append(f"{project.name} has no session with Fused.ply; fuse a scan in CrealityScan first")
    elif len(fused) == 1 and start_pose is None:
        reasons.append(f"{project.name} has one fused scan: nothing to merge (scan_bridge merge cleans and caps "
                       "it on its own, see single.py)")
    elif not any(s.index == reference for s in project.fused_sessions):
        reasons.append(f"session {reference} has no Fused.ply; --reference must be one of "
                       + ", ".join(str(s.index) for s in project.fused_sessions))

    pose = None
    if start_pose is not None:
        context["start_pose"] = str(start_pose)
        try:
            pose = load_pose(start_pose)
        except Exception as e:                # noqa: BLE001 - any unreadable file is a refusal
            reasons.append(f"start pose {start_pose} is unreadable: {e}")
        else:
            context["start_pose_det"] = float(np.linalg.det(pose[:3, :3])) if pose.shape == (4, 4) else None
            reasons += [f"start pose refused: {p}" for p in pose_problems(pose)]
        if len(fused) != 2:
            reasons.append("a start pose is applied to every detail scan, so it needs exactly two fused scans "
                           f"({project.name} has {len(fused)})")

    if reasons:
        gate = refusal(reasons, **context)
        write_gate(out, gate)
        return gate

    tools = merge_tools(home)
    log(f"== Staging {len(fused)} fused scans from {project.dir}"
        + (" and " + ", ".join(p.name for p in add) if add else ""))
    staged = stage_inputs(project, reference, out, log=log, add=add, supports=supports, leave_out=leave_out)
    ref, details = staged[0]["file"], [s["file"] for s in staged[1:]]

    if pose is not None:
        pose_file = out / "inputs" / "start_pose.npy"
        np.save(pose_file, pose)              # run exactly the matrix that was checked
        cmd = [str(tools["python"]), str(tools["stitch_with_pose"]), str(pose_file)]
    else:
        cmd = [str(tools["python"]), str(tools["stitch"])]
    cmd += ["--reference", ref, *(["--detail", *details] if details else []), "--out", str(out), *RECIPE,
            *stitch_args]
    context.update(command=cmd, inputs=staged)
    log("== Running " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    if dry_run:
        return {"verdict": "dry-run", "pass": None, **context}

    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    with open(out / "run.log", "w", encoding="utf-8") as logf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", cwd=str(tools["home"]), env=env)
        for line in proc.stdout:
            logf.write(line)
            logf.flush()
            log(line.rstrip())
        code = proc.wait()
    context["exit_code"] = code

    previous = None
    if compare_to is not None and code == 0 and (out / "merged_mesh.ply").is_file():
        from .compare import merged_mesh_of, mesh_distance
        log(f"== Comparing with {compare_to}")
        previous = mesh_distance(out / "merged_mesh.ply", merged_mesh_of(compare_to))
        log(f"  median {previous['median_mm']:.4f} mm (this->other {previous['this_to_other']['median_mm']:.4f}, "
            f"other->this {previous['other_to_this']['median_mm']:.4f})")

    gate = evaluate(out, expected_scans=[s["name"] for s in staged], previous=previous,
                    previous_tolerance=compare_tolerance)
    if code != 0:
        detail = f"stitch_scans exited with code {code} (see run.log)"
        gate["checks"].insert(0, {"check": "merge_ran", "pass": False, "detail": detail})
        gate["reasons"].insert(0, detail)
        gate["verdict"], gate["pass"] = "fail", False
    gate = {**context, **gate}
    write_gate(out, gate)
    from .fallback import apply_fallback, fallback_allowed
    if not gate["pass"] and fallback_allowed(gate) and (out / "merged_mesh.ply").is_file():
        gate = apply_fallback(out, gate, log=log)
    return gate
