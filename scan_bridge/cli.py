"""scan_bridge command line.

    scan_bridge list [--json]
    scan_bridge merge <project> [--reference N] [--start-pose T.npy] [--compare-to DIR] [-- stitch args]
    scan_bridge gate <result_dir> [--compare-to DIR] [--write]
    scan_bridge new [--dry-run] [--retry-failed]          (every project with no prepared part yet)
    scan_bridge prepare <result_dir> [--triangles N] [--keep-frame] [--points] [--convert] [--no-solidcraft]
    scan_bridge export <result_dir> [--out DIR] [--part NAME]

Exit codes: 0 = done / gate passed, 1 = gate failed, 2 = refused or bad arguments.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .gate import evaluate, format_gate, write_gate
from .merge import home_dir, merge_project
from .projects import default_projects_dir, find_project, format_listing, listing_json, scan_projects


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="scan_bridge", description="Read CrealityScan projects, merge them behind a "
                                 "quality gate, and hand the result to a CAD program.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="list every CrealityScan project and its scans (reads files only)")
    p.add_argument("--projects-dir", type=Path, help=f"default: {default_projects_dir()}")
    p.add_argument("--json", action="store_true", help="print JSON instead of a table")

    p = sub.add_parser("merge", help="merge a project's Fused.ply scans with stitch_scans.py and gate the result",
                       description="Arguments after a bare -- go to stitch_scans.py unchanged, "
                                   "e.g. -- --max-from-ref 20 --expect 79.3 32.9 12.6")
    p.add_argument("project", help="Project_YYYYMMDDhhmmss, a unique tail of it (145213), or its folder")
    p.add_argument("--projects-dir", type=Path)
    p.add_argument("--out", type=Path, help="result folder (default: <home>/result_bridge/<project>)")
    p.add_argument("--reference", type=int, default=1, metavar="N",
                   help="session number (as `list` shows it) to use as the reference scan (default 1)")
    p.add_argument("--start-pose", type=Path, metavar="T.npy",
                   help="hand-checked 4x4 start pose for the detail scan (two-scan projects); refused if mirrored")
    p.add_argument("--compare-to", type=Path, metavar="DIR",
                   help="earlier merge folder (or mesh) the new merge must match")
    p.add_argument("--compare-tolerance", type=float, metavar="MM", help="default 0.02 mm median")
    p.add_argument("--no-prepare", action="store_true", help="stop after the gate (no design-ready part)")
    p.add_argument("--full-export", action="store_true",
                   help="also write the full-resolution hand-off (export): 300+ MB, for deviation work only")
    p.add_argument("--part", help="name of the part files (default: the project's name)")
    _prepare_options(p)
    p.add_argument("--dry-run", action="store_true", help="stage inputs and print the merge command only")

    p = sub.add_parser("new", help="run merge + prepare on every project that has no prepared part yet",
                       description="The pipeline for new scans: every CrealityScan project with a fused scan and "
                                   "no <home>/result_bridge/<project>/part/prepare.json is merged (or, with one "
                                   "scan, cleaned and capped), gated and prepared, then a summary is printed. "
                                   "Projects whose gate failed before are skipped unless --retry-failed.")
    p.add_argument("--projects-dir", type=Path)
    p.add_argument("--dry-run", action="store_true", help="list what would run, run nothing")
    p.add_argument("--retry-failed", action="store_true", help="also rerun projects whose gate failed before")
    _prepare_options(p)

    p = sub.add_parser("gate", help="gate an existing stitch_scans result folder")
    p.add_argument("result_dir", type=Path)
    p.add_argument("--compare-to", type=Path, metavar="DIR")
    p.add_argument("--compare-tolerance", type=float, metavar="MM")
    p.add_argument("--write", action="store_true", help="also write gate.json into the folder")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("prepare", help="make the design-ready part: light, closed, laid square, into SolidCraft",
                       description="Reduce a gated merge to a light, closed mesh laid square on the axes, write "
                                   "it with a light copy of the scanned points, and insert it into a SolidCraft "
                                   "design (when solidcraft-cli is found: SOLIDCRAFT_CLI, else the newest build "
                                   "in D:/Projects/SolidCraft/bin).")
    p.add_argument("result_dir", type=Path)
    p.add_argument("--out", type=Path, help="default: <result_dir>/part")
    p.add_argument("--part", help="base name of the files (default: the result folder's name)")
    p.add_argument("--force", action="store_true", help="prepare even though the gate did not pass (recorded)")
    _prepare_options(p)

    p = sub.add_parser("export", help="write the full-resolution CAD hand-off (OBJ/STL copies, points, script)")
    p.add_argument("result_dir", type=Path)
    p.add_argument("--out", type=Path, help="default: <result_dir>/solidcraft")
    p.add_argument("--part", help="base name of the files (default: the result folder's name)")
    p.add_argument("--force", action="store_true", help="export even though the gate did not pass (recorded)")
    return ap


def _prepare_options(p):
    from .prepare import DEFAULT_TRIANGLES
    p.add_argument("--triangles", type=int, default=DEFAULT_TRIANGLES,
                   help=f"triangle budget of the part (default {DEFAULT_TRIANGLES:,d}; 50,000 at most)")
    p.add_argument("--keep-frame", action="store_true", help="keep the scanner's coordinates (do not lay square)")
    p.add_argument("--points", action="store_true", help="also insert the light point copy into the design")
    p.add_argument("--convert", action="store_true", help="also run mesh.convert to an editable solid (slow)")
    p.add_argument("--no-solidcraft", action="store_true", help="write the files only; do not run solidcraft-cli")


def _prepare(args, result_dir, part, force=False) -> int:
    from .export import GateNotPassed
    from .prepare import prepare_part
    try:
        m = prepare_part(result_dir, out=getattr(args, "out_part", None), part=part, triangles=args.triangles,
                         square=not args.keep_frame, force=force, with_points=args.points, convert=args.convert,
                         run=not args.no_solidcraft)
    except GateNotPassed as e:
        print(e, file=sys.stderr)
        return 2
    sc = m.get("solidcraft")
    if sc is not None and not sc.get("ok"):
        return 1
    return 0 if m["part_mesh"]["closed"] and not m["needs_rescan"] else 1


def _new(args) -> int:
    root = args.projects_dir or default_projects_dir()
    todo, rows = [], []
    for p in scan_projects(root):
        out = home_dir() / "result_bridge" / p.name
        prep, gate = out / "part" / "prepare.json", out / "gate.json"
        if not p.fused_sessions:
            rows.append((p.name, "skipped: no fused scan (preview clouds only)", None))
        elif prep.is_file():
            rows.append((p.name, "done before", prep))
        elif gate.is_file() and not json.loads(gate.read_text()).get("pass") and not args.retry_failed:
            rows.append((p.name, "skipped: its gate failed before (see gate.json; --retry-failed)", None))
        else:
            todo.append(p)
    print(f"{len(todo)} project(s) to run" + (": " + ", ".join(p.name for p in todo) if todo else ""))
    if args.dry_run:
        for name, what, _ in rows:
            print(f"  {name}  {what}")
        return 0
    worst = 0
    for p in todo:
        print(f"\n######## {p.name}")
        argv = ["merge", p.name, "--triangles", str(args.triangles)]
        if args.projects_dir:
            argv += ["--projects-dir", str(args.projects_dir)]
        for flag in ("keep_frame", "points", "convert", "no_solidcraft"):
            if getattr(args, flag):
                argv.append("--" + flag.replace("_", "-"))
        code = main(argv)
        worst = max(worst, code)
        prep = home_dir() / "result_bridge" / p.name / "part" / "prepare.json"
        rows.append((p.name, {0: "ready", 1: "needs a look", 2: "refused"}.get(code, f"exit {code}"),
                     prep if prep.is_file() else None))
    print("\n== Summary")
    for name, what, prep in sorted(rows):
        line = f"  {name}  {what}"
        if prep is not None:
            m = json.loads(prep.read_text())
            pm, sc = m["part_mesh"], m.get("solidcraft") or {}
            line += (f"  | {' x '.join(f'{e:.1f}' for e in pm['size_mm'])} mm, {pm['triangles']:,d} triangles, "
                     f"closed {pm['closed']}, unscanned {m.get('unscanned_guess_pct', '?')}%"
                     + ("  RESCAN" if m.get("needs_rescan") else "")
                     + (f", design {Path(m['result_dir']) / 'part' / m['design']}" if sc.get("ok") else ""))
        print(line)
    return worst


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough = []
    if "--" in argv:
        k = argv.index("--")
        argv, passthrough = argv[:k], argv[k + 1:]
    args = _parser().parse_args(argv)
    if passthrough and args.cmd != "merge":
        print("arguments after -- only apply to merge", file=sys.stderr)
        return 2

    if args.cmd == "list":
        root = args.projects_dir or default_projects_dir()
        projects = scan_projects(root)
        if args.json:
            print(json.dumps(listing_json(projects, root), indent=2))
        else:
            print(format_listing(projects, root))
        return 0

    if args.cmd == "merge":
        try:
            project = find_project(args.project, args.projects_dir)
        except (LookupError, FileNotFoundError) as e:
            print(e, file=sys.stderr)
            return 2
        out = args.out or (home_dir() / "result_bridge" / project.name)
        if len(project.fused_sessions) == 1 and args.start_pose is None and not passthrough:
            from .single import single_scan
            if args.dry_run:
                print(f"{project.name} has one fused scan: it would be cleaned and capped, not merged")
                return 0
            gate = single_scan(project, out)
            print()
            print(format_gate(gate))
            print(f"(written to {Path(out) / 'gate.json'})")
            if not gate["pass"]:
                return 1
            if not args.no_prepare:
                print()
                return _prepare(args, out, args.part or project.name)
            return 0
        gate = merge_project(project, out, reference=args.reference, start_pose=args.start_pose,
                             stitch_args=passthrough, compare_to=args.compare_to,
                             compare_tolerance=args.compare_tolerance, dry_run=args.dry_run)
        if args.dry_run:
            return 0
        print()
        if gate.get("refused_before_merge"):
            print("Refused before merging:")
            for r in gate["reasons"]:
                print(f"  - {r}")
            print(f"(written to {Path(out) / 'gate.json'})")
            return 2
        print(format_gate(gate))
        print(f"(written to {Path(out) / 'gate.json'})")
        if not gate["pass"]:
            return 1
        if args.full_export:
            from .export import export_for_cad
            print()
            export_for_cad(out)
        if not args.no_prepare:
            print()
            return _prepare(args, out, args.part or project.name)
        return 0

    if args.cmd == "new":
        return _new(args)

    if args.cmd == "gate":
        previous = None
        if args.compare_to:
            from .compare import merged_mesh_of, mesh_distance
            previous = mesh_distance(merged_mesh_of(args.result_dir), merged_mesh_of(args.compare_to))
        gate = evaluate(args.result_dir, previous=previous, previous_tolerance=args.compare_tolerance)
        print(json.dumps(gate, indent=2) if args.json else format_gate(gate))
        if args.write:
            write_gate(args.result_dir, gate)
        return 0 if gate["pass"] else 1

    if args.cmd == "prepare":
        args.out_part = args.out
        return _prepare(args, args.result_dir, args.part, force=args.force)

    if args.cmd == "export":
        from .export import GateNotPassed, export_for_cad
        try:
            export_for_cad(args.result_dir, out=args.out, part=args.part, force=args.force)
        except GateNotPassed as e:
            print(e, file=sys.stderr)
            return 2
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
