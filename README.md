# scan_bridge

Reads CrealityScan project folders, merges a project's scans with the existing
`stitch_scans.py` behind a numeric quality gate, and writes the files a CAD
program needs (mesh copies at sizes it accepts, the scanned points, and an
insert script for `solidcraft-cli`).

It reads CrealityScan's files and never drives its window (automated clicks are
ignored by CrealityScan 4.3.3 anyway). Licensed MIT OR Apache-2.0.

## Layout it expects

```
D:\Projects\CrealityScan\          <- "home": stitch_scans.py, stitch_with_pose.py, .venv
D:\Projects\CrealityScan\scan_bridge\   <- this repo
%LOCALAPPDATA%\Creality\CrealityScan\Projects\<project>\project.obp
```

Override with `SCAN_BRIDGE_HOME` (folder with `stitch_scans.py` and `.venv`) and
`SCAN_BRIDGE_PROJECTS` (the CrealityScan projects folder). Run it with the merge
venv: `scan_bridge.cmd <command>`, or
`..\.venv\Scripts\python.exe -m scan_bridge <command>` from this folder.

## Commands

### `scan_bridge list [--json]`

Every project, its sessions in `project.obp` order, and what each session holds:

* `Fused.ply`: the fused mesh (faces and normals). Merges use these.
* `model.ply`: a preview point cloud with no faces. A project with only these
  was never fused and is flagged `NO Fused.ply`; it cannot be merged.

Session numbers in the listing are what `merge --reference` takes.

### `scan_bridge merge <project> [--reference N] [--start-pose T.npy] [--compare-to DIR] [-- stitch args]`

`<project>` is `Project_20261109145213`, a unique tail such as `145213`, or the
folder. The merge:

1. refuses up front (exit 2, `gate.json` with the reasons) a project with fewer
   than two fused scans, and a `--start-pose` that is not a proper rotation:
   det(R) <= 0 is a mirror image, which ICP keeps and symmetric checks miss;
2. copies each `Fused.ply` to `<out>/inputs/scanN.ply` (N = session number;
   CrealityScan's own files are only read) and records the mapping in
   `inputs/inputs.json`;
3. runs `stitch_scans.py --res 0.2 --trim-edges 1.5 --min-piece 0.01` in the
   merge venv (or `stitch_with_pose.py` with a checked start pose; two-scan
   projects only), logging to `<out>/run.log`. Arguments after `--` are passed
   on, for example `-- --max-from-ref 20` for a thin plate whose reference
   does not cover the whole part, or `-- --expect L W T` with caliper readings;
4. gates the result and writes `<out>/gate.json`;
5. on a pass, writes the CAD hand-off (see `export`), unless `--no-export`.

`<out>` defaults to `<home>\result_bridge\<project>`. Exit code 0 = pass,
1 = gate failed, 2 = refused.

### The gate

| Check | Limit | From |
| --- | --- | --- |
| every transform right-handed and rigid | det(R) > 0, within 0.001 of 1 | `transforms.json` |
| each detail scan agrees with the reference | median <= 0.15 mm | `transforms.json` (`dev_median_mm`) |
| surface filled in by Poisson | under 3 % | `report.txt` |
| surface closed | no open edges | `report.txt` |
| no "ballooned" warning | none | `report.txt` |
| matches an earlier merge (`--compare-to`) | median <= 0.02 mm, both ways | sampled surface distance |

Notes stitch_scans prints (another pose fits almost as well; joint refinement
reverted) are copied into `gate.json` as warnings but do not fail it.

### `scan_bridge gate <result_dir> [--compare-to DIR] [--write]`

Gate an existing stitch_scans folder. It prints the verdict and writes
`gate.json` only with `--write`.

### `scan_bridge export <result_dir> [--out DIR] [--part NAME]`

Only for a folder whose `gate.json` passed. Writes into `<result_dir>\solidcraft\`:

| File | What |
| --- | --- |
| `<part>_full.obj` / `.stl` | the whole merge, vertex normals in the OBJ |
| `<part>_300k.obj` / `.stl` | the 300,000-triangle copy |
| `<part>_50k.obj` / `.stl` | at most 50,000 triangles, for `mesh.convert` (standard) |
| `fused_points.ply` | the scanned points, for `pointcloud.deviation` |
| `solidcraft_insert.json` | `solidcraft-cli run` script: `file.insert_mesh` the full OBJ and `pointcloud.insert` the points, both in the file's coordinates |
| `handoff.json` | triangle counts, how far each copy is from the full mesh, the command line |

Run the script with

```
solidcraft-cli run --script-relative <dir>\solidcraft_insert.json --save <dir>\<part>.sc --results --json-out <dir>\solidcraft_results.json
```

OBJ, not PLY, carries the normals: SolidCraft drops PLY normals on mesh insert.
`handoff.json` also counts edges shared by three or more triangles and
non-manifold vertices. Poisson output is closed but can carry a few of these
(the white lid: 47 such edges in the full mesh, 7 non-manifold vertices in the
50k copy), so `mesh.convert` may need `repair: true`.

A Windows `solidcraft-cli` (0.58.0, built on the Forgejo runner from branch
`ci/forgejo-solidcraft-cli-windows` of the owner's fork) is at
`D:\Projects\SolidCraft\bin\solidcraft-cli-4163bc0649df-5\`. On the white lid the
script ran headless in 13 s, both steps succeeded, and the saved design reopened
with the scanned points on the mesh body at a 0.0013 mm median (see the result's
`handoff.json`). SolidCraft measured that mesh body as not closed.
Command and parameter names were taken from SolidCraft's sources
(`crates/engine/src/cmd/file.rs`, `point_cloud.rs`, `mesh.rs`, `docs/scripts.md`).

## Tests

```
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests that need the real scan data (the CrealityScan projects folder,
`scans\case_back_2026-11-09`, `result_lid_white`, `result_case_back_MIRRORED`)
skip when it is absent. They include the mirrored case-back start pose being
refused before anything runs, and the old mirrored back-plate merge failing the
gate on det(T) alone while passing every numeric check.

## Not in here

ScanRuler is a separate AGPL program; this repo contains none of its code and
would reach it only over its MCP server. Scan data and results (`scans/`,
`result_*`) stay out of git.
