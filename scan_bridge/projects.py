"""Find CrealityScan projects on disk and describe their scans.

CrealityScan 4.3.x writes one folder per project under
``%LOCALAPPDATA%\\Creality\\CrealityScan\\Projects``. ``project.obp`` lists the
sessions (scan passes) in order; each session folder holds

* ``result\\Fused.ply``: the fused mesh, with vertex normals and faces, in the
  session's own frame. This is what a merge uses.
* ``result\\model.ply``: a preview point cloud (colour and normals, no faces).
  A session that only has this was never fused, so it cannot be merged.

Everything here only reads files. Nothing touches the CrealityScan window.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .obp import read_obp

PLY_HEADER_LIMIT = 64 * 1024


def default_projects_dir() -> Path:
    env = os.environ.get("SCAN_BRIDGE_PROJECTS")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "Creality" / "CrealityScan" / "Projects"


@dataclass
class PlyHeader:
    format: str = ""
    vertices: int = 0
    faces: int = 0
    vertex_properties: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def has_normals(self) -> bool:
        return {"nx", "ny", "nz"} <= set(self.vertex_properties)

    @property
    def has_colors(self) -> bool:
        return {"red", "green", "blue"} <= set(self.vertex_properties)


def read_ply_header(path) -> PlyHeader:
    """Element counts and vertex properties from a PLY header (the body is not read)."""
    h = PlyHeader()
    try:
        with open(path, "rb") as f:
            head = f.read(PLY_HEADER_LIMIT)
    except OSError as e:
        h.error = str(e)
        return h
    end = head.find(b"end_header")
    if not head.startswith(b"ply") or end < 0:
        h.error = "not a PLY file (no header)"
        return h
    element = None
    for line in head[:end].decode("ascii", "replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format" and len(parts) > 1:
            h.format = parts[1]
        elif parts[0] == "element" and len(parts) == 3:
            element = parts[1]
            if element == "vertex":
                h.vertices = int(parts[2])
            elif element == "face":
                h.faces = int(parts[2])
        elif parts[0] == "property" and element == "vertex":
            h.vertex_properties.append(parts[-1])
    return h


@dataclass
class Session:
    index: int                 # 1-based position in project.obp
    id: str
    dir: Path
    fused: Path | None = None
    fused_header: PlyHeader | None = None
    model: Path | None = None
    model_header: PlyHeader | None = None

    @property
    def kind(self) -> str:
        if self.fused is not None:
            return "fused"
        if self.model is not None:
            return "preview"
        return "missing" if not self.dir.is_dir() else "empty"


@dataclass
class Project:
    name: str
    dir: Path
    data_dir: str | None = None
    sessions: list[Session] = field(default_factory=list)
    project_results: list[tuple[Path, PlyHeader]] = field(default_factory=list)
    error: str | None = None

    @property
    def created(self) -> datetime | None:
        m = STAMP.match(self.name)
        if not m:
            return None
        try:
            return datetime.strptime(m.group(1), "%Y%m%d%H%M%S")
        except ValueError:
            return None

    @property
    def fused_sessions(self) -> list[Session]:
        return [s for s in self.sessions if s.fused is not None]

    @property
    def preview_only(self) -> bool:
        """Has scans, but not one of them was fused into a mesh."""
        return not self.fused_sessions and any(s.model is not None for s in self.sessions)

    @property
    def no_fused(self) -> bool:
        return not self.fused_sessions


def _file(path: Path) -> Path | None:
    return path if path.is_file() else None


def read_project(folder) -> Project:
    folder = Path(folder)
    p = Project(name=folder.name, dir=folder)
    obp = folder / "project.obp"
    if not obp.is_file():
        p.error = "no project.obp"
        return p
    try:
        meta = read_obp(obp)
    except OSError as e:
        p.error = f"project.obp unreadable: {e}"
        return p
    p.data_dir = meta.get("data_dir") if isinstance(meta.get("data_dir"), str) else None
    sessions = meta.get("sessions")
    if not isinstance(sessions, list):
        p.error = "project.obp lists no sessions"
        sessions = []
    for k, sid in enumerate(sessions, start=1):
        sid = str(sid)
        sdir = folder / sid
        s = Session(index=k, id=sid, dir=sdir,
                    fused=_file(sdir / "result" / "Fused.ply"),
                    model=_file(sdir / "result" / "model.ply"))
        if s.fused:
            s.fused_header = read_ply_header(s.fused)
        if s.model:
            s.model_header = read_ply_header(s.model)
        p.sessions.append(s)
    if p.data_dir:
        res = folder / p.data_dir / "result"
        if res.is_dir():
            for f in sorted(res.glob("*.ply")):
                p.project_results.append((f, read_ply_header(f)))
    return p


def scan_projects(root=None) -> list[Project]:
    root = Path(root) if root else default_projects_dir()
    if not root.is_dir():
        raise FileNotFoundError(f"no CrealityScan projects folder at {root}")
    return [read_project(d) for d in sorted(root.iterdir()) if d.is_dir() and (d / "project.obp").exists()]


STAMP = re.compile(r"Project_(\d{14})(?![0-9])")      # also matches a renamed "Project_<stamp>-lid-v2"


def _matches(name: str, spec: str) -> bool:
    """A unique tail of the name (145213, or lid-v2 of a renamed project) or of its time stamp."""
    m = STAMP.match(name)
    return name.endswith(spec) or bool(m and m.group(1).endswith(spec))


def find_project(spec, root=None) -> Project:
    """A project by folder path, full name (Project_20261109145213), a unique tail of its name or time
    stamp (145213), or of a name CrealityScan was given a label in (Project_20261210155456-calc-v2:
    155456 or calc-v2)."""
    path = Path(spec)
    if path.is_dir() and (path / "project.obp").exists():
        return read_project(path)
    root = Path(root) if root else default_projects_dir()
    exact = root / str(spec)
    if (exact / "project.obp").exists():
        return read_project(exact)
    hits = [d for d in sorted(root.iterdir()) if d.is_dir() and _matches(d.name, str(spec))
            and (d / "project.obp").exists()] if root.is_dir() else []
    if len(hits) == 1:
        return read_project(hits[0])
    if not hits:
        raise LookupError(f"no CrealityScan project matches {spec!r} in {root}")
    raise LookupError(f"{spec!r} matches several projects: {', '.join(h.name for h in hits)}")


# ---------------------------------------------------------------- printing

def _mb(path: Path) -> str:
    return f"{path.stat().st_size / 1e6:6.1f} MB"


def describe_session(s: Session) -> str:
    if s.fused is not None:
        h = s.fused_header
        if h.error:
            what = f"Fused.ply  unreadable header: {h.error}"
        else:
            normals = "normals" if h.has_normals else "NO normals"
            what = f"Fused.ply  mesh {h.faces:>9,d} triangles, {normals}  {_mb(s.fused)}"
            if h.faces == 0:
                what += "  ! no faces"
        return what
    if s.model is not None:
        h = s.model_header
        return f"model.ply  preview cloud {h.vertices:,d} points, no faces (not fused)  {_mb(s.model)}"
    return "no result files" if s.kind == "empty" else "session folder missing"


def format_listing(projects: list[Project], root: Path) -> str:
    lines = [f"CrealityScan projects in {root}  ({len(projects)} projects)", ""]
    for p in projects:
        when = p.created.strftime("%Y-%m-%d %H:%M") if p.created else "?"
        nf = len(p.fused_sessions)
        head = f"{p.name}  {when}  {len(p.sessions)} session{'s' * (len(p.sessions) != 1)}, {nf} with Fused.ply"
        if p.error:
            head += f"   ! {p.error}"
        elif p.preview_only:
            head += "   ! NO Fused.ply: preview point clouds only, never fused"
        elif p.no_fused:
            head += "   ! NO Fused.ply"
        elif nf == 1:
            head += "   (one fused scan: merge cleans and closes it alone)"
        lines.append(head)
        for s in p.sessions:
            lines.append(f"  {s.index}  {s.id:<30s} {describe_session(s)}")
        for f, h in p.project_results:
            lines.append(f"     project result {f.name}: {h.vertices:,d} vertices, {h.faces:,d} faces")
        lines.append("")
    flagged = [p.name for p in projects if p.no_fused]
    lines.append(f"{len(projects)} projects, {sum(len(p.fused_sessions) for p in projects)} fused scans.")
    if flagged:
        lines.append(f"{len(flagged)} without Fused.ply (cannot be merged): {', '.join(flagged)}")
    return "\n".join(lines)


def listing_json(projects: list[Project], root: Path) -> dict:
    def hdr(h: PlyHeader | None):
        if h is None:
            return None
        return {"vertices": h.vertices, "faces": h.faces, "normals": h.has_normals,
                "colors": h.has_colors, "error": h.error}

    return {
        "projects_dir": str(root),
        "projects": [{
            "name": p.name,
            "dir": str(p.dir),
            "created": p.created.isoformat() if p.created else None,
            "data_dir": p.data_dir,
            "error": p.error,
            "fused_sessions": len(p.fused_sessions),
            "no_fused": p.no_fused,
            "preview_only": p.preview_only,
            "sessions": [{
                "index": s.index, "id": s.id, "kind": s.kind,
                "fused": str(s.fused) if s.fused else None, "fused_ply": hdr(s.fused_header),
                "model": str(s.model) if s.model else None, "model_ply": hdr(s.model_header),
            } for s in p.sessions],
            "project_results": [{"file": str(f), "ply": hdr(h)} for f, h in p.project_results],
        } for p in projects],
    }
