# scan_bridge

Reads CrealityScan project folders, merges a project's scans with the existing
`stitch_scans.py` behind a numeric quality gate, and turns the result into a
design-ready part for SolidCraft: a light, closed mesh (20,000 triangles by
default) laid square on the axes, inserted into a SolidCraft design.

After a scanning session, one command runs every project that has no part yet:

```
scan_bridge.cmd new --convert
```

For each project it merges the scans (or, for a one-scan project, cleans the
scan and caps its openings), gates the result, prepares the part, draws a
preview, and, when `solidcraft-cli` is found, writes `<part>.sc` with the part
as a closed solid. Then it prints a summary: size, how much of each part was
never scanned, and which parts need a rescan. One project at a time:
`scan_bridge.cmd merge <project> --convert`. The 1 to 3 million triangle merge
never goes into SolidCraft.

Each part gets a verdict in `prepare.json`:

* `ready`: closed, and almost all of it scanned;
* `check`: usable, but over 5 % of its surface is capped over uneven
  openings; look at the orange in the preview before trusting its shape;
* `rescan`: over 25 % of its surface never scanned (flat caps excepted), or
  not closed; use it for rough layout only.

Exit codes: 0 = ready, 1 = written but `check` / `rescan`, gate failed or
SolidCraft failed, 2 = refused.

### Filling the gaps with a rescan

When a part is `check` or `rescan`, `prepare` says which sides the missing
surface faces, in the part's own frame (longest side X, shortest Z, resting
on Z = 0), for example:

```
to fill the gaps, rescan it and show the scanner the underside (-Z, the side it rests on) 61%, the +Y side 18%
```

The same line is on the preview, and `prepare.json` has the split
(`preview.missing_by_side`). Then scan it again, showing the scanner those
sides, fuse the scan in CrealityScan, and either:

* **add the scan to the same CrealityScan project** (easiest): `new` sees that
  the project's fused scans changed since its last merge and runs it again
  with every scan, even if its gate failed before; or
* **save it as a project of its own** and merge it in:
  `scan_bridge.cmd merge <old project> --add <new project> --convert`. Its
  scans join the merge as detail scans (`inputs\p<last 6 digits>_scanN.ply`),
  `gate.json` remembers the added project, `new` lists it as merged into the
  old one, and a later scan in either project reruns the merge.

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

### `scan_bridge merge <project> [--add PROJECT] [--reference N] [--support N=MM] [--leave-out N] [--start-pose T.npy] [--compare-to DIR] [-- stitch args]`

`<project>` is `Project_20261109145213`, a unique tail such as `145213`, or the
folder. The merge:

1. refuses up front (exit 2, `gate.json` with the reasons) a project with no
   fused scan, and a `--start-pose` that is not a proper rotation: det(R) <= 0
   is a mirror image, which ICP keeps and symmetric checks miss. A project with
   one fused scan takes the one-scan path instead (below);
2. copies each `Fused.ply` to `<out>/inputs/raw/scanN.ply` (N = session
   number; CrealityScan's own files are only read), records the mapping in
   `inputs/inputs.json`, and writes the copy the merge reads,
   `<out>/inputs/scanN.ply`, with **the platform the part stood on cut away**
   (`base.py`). A platform scanned with marker tracking otherwise rules the
   alignment: the scans line up platform on platform. A plane counts as a
   platform only if it holds 10 % of the scan, faces the rest of it (the part
   stands on it) and is at least 1.5 times as wide as the part, so a part's own
   flat face or the floor inside a shell is never cut. The four largest planes
   are tried (a part on its edge shows its own faces as bigger planes), a flat
   base under the platform (a turntable disc on its base) is left out of
   "faces the rest", and after a cut the check runs again, for a parallel
   platform only. `--support N=MM` also cuts everything less than MM above the
   platform from scan N: the putty or rod the part was propped on, which no
   plane test can tell from the part (the other scans supply what goes with it);
3. runs `stitch_scans.py --res 0.2 --trim-edges 1.5 --min-piece 0.01` in the
   merge venv (or `stitch_with_pose.py` with a checked start pose; two-scan
   projects only), logging to `<out>/run.log`. Arguments after `--` are passed
   on, for example `-- --max-from-ref 20` for a thin plate whose reference
   does not cover the whole part, or `-- --expect L W T` with caliper readings;
4. gates the result and writes `<out>/gate.json`. If every alignment check
   passed and only the Poisson surface failed (filled in, closed, ballooned),
   it falls back (below);
5. on a pass or a fallback, prepares the design-ready part (see `prepare`; its
   options are taken here too), unless `--no-prepare`. `--full-export` also
   writes the full-resolution hand-off (see `export`; a pass only).

Flipped scans of a thin or shell-like part (top up, then bottom up) share only
their edges, and every good fit between them puts one half inside the other.
Scan the part once on its edge so both faces show, and merge with that scan as
`--reference N`. `new` reruns keep `--reference` and `--support`; arguments
after `--` are not kept.

`--leave-out N` (repeatable) merges without scan N, which stays in the
project: a scan that disagrees with the rest because a thin part flexed on
its support, or one whose surface bridges holes the other scans show open.
The reference cannot be left out. `gate.json` records it as `left_out`, and
`new` keeps it out on a rerun and does not count it as a new scan.

`--add PROJECT` (repeatable) merges in the fused scans of another project,
a rescan of the same part saved on its own (see "Filling the gaps" above).

`<out>` defaults to `<home>\result_bridge\<project>`.

**One fused scan** (`single.py`): no alignment and no Poisson. Poisson closes a
scan's open side with surface it invents; on `Project_20261109171102` (one
scan of the keypad device) it invented 43 % of the surface and made a 21.9 mm
part 73.7 mm thick, and the gate refused it. Instead the scan surface is
kept: loose pieces dropped and 0.5 mm cut off its ragged open edge (with
`stitch_scans.clean_mesh`; a single scan's edge is where it reaches farthest,
so 1.5 mm would cost size: 17.47 -> 16.17 mm on that scan), written as
`scan_surface.ply` with points spread 0.2 mm apart over it. The gate passes
with a note, and `prepare` caps every opening.

**Fallback when only the Poisson surface failed** (`fallback.py`). If the
scans line up but a side no scan saw made Poisson bulge, the gate's verdict
is `fallback`: the merge is cut back to the triangles with a scanned point
within 1 mm (the gate's own filled-in measure), written as
`trimmed_merge.ply`, and `prepare` caps every opening of that, so the part is
still made and its verdict says how much of it is a guess. A failed
alignment, handedness check or crash never falls back. On the two merges
that bulged, cutting back kept far more real surface than the best single
scan would:

| Project | Poisson merge | Cut back and capped | Best single scan |
| --- | --- | --- | --- |
| `Project_20261109154816` (thin plate) | 206 x 206 x 23 mm, 54 % invented | 125.4 x 79.1 x 9.3 mm, 42 % unscanned | 53 % unscanned |
| `Project_20261109170447` | 26.5 % filled in, ballooned | 37.1 x 37.1 x 22.7 mm, 25 % unscanned | 49 % unscanned |

Both still come out `rescan`: the fallback gives a part to lay out against,
and the rescan advice says which sides to scan to finish it.

### `scan_bridge new [--dry-run] [--retry-failed] [prepare options]`

Runs `merge` (and so `prepare`) on every project with a fused scan and no
`result_bridge\<project>\part\prepare.json` yet, then prints a summary.
Projects whose gate failed before are skipped unless `--retry-failed`;
preview-only projects are skipped.

A project whose fused scans changed since its last merge (its session ids,
plus those of any project merged in with `--add`, against the ones in
`gate.json`) runs again, prepared before or not, gate failed before or not:
that is a rescan added in CrealityScan. It reruns with the same `--add`
projects. A project merged into another with `--add` is not run on its own.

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

### `scan_bridge prepare <result_dir> [--triangles N] [--keep-frame] [--points] [--convert] [--no-solidcraft]`

The design-ready part, for a folder whose `gate.json` passed (`--force` to go
past a failed gate; recorded). No hand work:

1. drops loose pieces under 5 % of the largest piece's area;
2. reduces the merge to `--triangles` (default 20,000; at most 49,000, under
   `mesh.convert`'s 50,000 limit), in two quadric-decimation stages;
3. repairs it until it is a clean closed solid: doubled and degenerate
   triangles, edges on 3+ triangles and bow-tie vertices removed, holes closed
   with a fan to their centre (a fan never re-uses an existing edge, so it
   cannot make a new 3-way edge), faces wound outward. Holes up to half the
   part's diagonal around are closed; after a one-scan project, every opening.
   An opening whose rim lies within 1 mm of one plane is counted as a flat cap
   (where the part sat on the table): a fair guess;
4. lays it square on the smallest box that fits around it: longest side along
   X, shortest along Z, heavier side down on Z = 0, centred on X and Y
   (`--keep-frame` keeps the scanner's coordinates). `part_frame.json` holds
   the matrix both ways; its determinant is checked to be +1;
5. measures how far the part strays from the full merge and from the scanned
   points, and how much of its surface has no scanned point within 1 mm. Over
   25 % of the surface unscanned and not a flat cap: verdict `rescan`, because
   that part's shape and size are guesses; over 5 % capped over uneven
   openings (a long uneven hole makes a fan that can stand out as a fin):
   verdict `check`; otherwise `ready`;
6. writes into `<result_dir>\part\`:

| File | What |
| --- | --- |
| `<part>.obj` / `.stl` | the part (OBJ with vertex normals) |
| `<part>_points.ply` | the scanned points within 2 mm of the part, 0.4 mm apart, in the part frame |
| `<part>_preview.png` | three views; surface with no scan within 1 mm (filled or capped) in orange, and which sides to show the scanner to fill it |
| `part_frame.json` | scan frame -> part frame and back |
| `solidcraft_part.json` | `file.insert_mesh` the part (crease angle 30 deg), then `inspect.measure`; `--points` adds the points, `--convert` adds `mesh.convert` (standard) |
| `<part>.sc`, `solidcraft_part_results.json` | the SolidCraft design and its measurements, when `solidcraft-cli` ran |
| `prepare.json` | every step's counts, the part's health and size, deviations, the verdict, which sides the unscanned surface faces (`preview.missing_by_side`), the SolidCraft result |

`solidcraft-cli` is `SOLIDCRAFT_CLI` if set, else the newest build in
`D:\Projects\SolidCraft\bin\solidcraft-cli-*\`, else `PATH`;
`--no-solidcraft` skips it. The exit code is 1 if the part is not closed or
SolidCraft failed.

On the white lid (`Project_20261109145213`, 2,350,998 triangles):

| | Full merge into SolidCraft (`export`) | Prepared part |
| --- | --- | --- |
| triangles | 2,350,998 | 20,028 |
| insert + measure | 13 s | 3.4 s |
| design file | 239 MB (model cache not saved) | 3.4 MB |
| closed in SolidCraft | no (93 edges on 3+ triangles) | yes, 22,638 mm^3 |
| `mesh.convert` to a solid | not finished in 15 min (the 50k copy, reconstruct + repair) | 23 s (standard), 8 MB |
| stray from the full merge | - | median 0.011 mm, 95 % within 0.041 mm |

`prepare` itself took 2.5 minutes, most of it the first decimation stage.

### `scan_bridge export <result_dir> [--out DIR] [--part NAME]`

The full-resolution hand-off, for deviation work: it is 300+ MB and the full
mesh slows SolidCraft to a crawl, so the pipeline does not write it unless
`merge --full-export`. Only for a folder whose `gate.json` passed. Writes into
`<result_dir>\solidcraft\`:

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
