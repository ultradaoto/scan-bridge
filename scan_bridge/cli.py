"""scan_bridge command line.

    scan_bridge list [--json]
    scan_bridge merge <project> [--reference N] [--start-pose T.npy] [--compare-to DIR] [-- stitch args]
    scan_bridge gate <result_dir> [--compare-to DIR] [--write]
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
    p.add_argument("--no-export", action="store_true", help="do not write the CAD hand-off files after a pass")
    p.add_argument("--dry-run", action="store_true", help="stage inputs and print the merge command only")

    p = sub.add_parser("gate", help="gate an existing stitch_scans result folder")
    p.add_argument("result_dir", type=Path)
    p.add_argument("--compare-to", type=Path, metavar="DIR")
    p.add_argument("--compare-tolerance", type=float, metavar="MM")
    p.add_argument("--write", action="store_true", help="also write gate.json into the folder")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("export", help="write the CAD hand-off (OBJ/STL copies, points, solidcraft-cli script)")
    p.add_argument("result_dir", type=Path)
    p.add_argument("--out", type=Path, help="default: <result_dir>/solidcraft")
    p.add_argument("--part", help="base name of the files (default: the result folder's name)")
    p.add_argument("--force", action="store_true", help="export even though the gate did not pass (recorded)")
    return ap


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
        if gate["pass"] and not args.no_export:
            from .export import export_for_cad
            print()
            export_for_cad(out)
        return 0 if gate["pass"] else 1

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
