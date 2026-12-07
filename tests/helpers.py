"""Shared fixtures: fake CrealityScan projects and paths to the real scan data, when present."""

import os
import struct
from pathlib import Path

HOME = Path(os.environ.get("SCAN_BRIDGE_HOME") or Path(__file__).resolve().parents[2])
REAL_PROJECTS = Path(os.environ.get("LOCALAPPDATA", "")) / "Creality" / "CrealityScan" / "Projects"
MIRRORED_POSE = HOME / "scans" / "case_back_2026-11-09" / "scan2_to_scan1_T_MIRRORED_do_not_use.npy"
GOOD_POSE = HOME / "scans" / "case_back_2026-11-09" / "scan2_to_scan1_T.npy"
LID_WHITE = HOME / "result_lid_white"
CASE_BACK_MIRRORED = HOME / "result_case_back_MIRRORED"
CASE_BACK = HOME / "result_case_back"


def write_ply(path, vertices=3, faces=1, normals=True, colors=False):
    """A small valid binary PLY: one triangle (or none), optionally with normals and colours."""
    props = ["x", "y", "z"] + (["nx", "ny", "nz"] if normals else [])
    header = ["ply", "format binary_little_endian 1.0", "comment File generated", f"element vertex {vertices}"]
    header += [f"property float {p}" for p in props]
    if colors:
        header += ["property uchar red", "property uchar green", "property uchar blue"]
    if faces:
        header += [f"element face {faces}", "property list uchar int vertex_indices"]
    header.append("end_header")
    body = b""
    for k in range(vertices):
        body += struct.pack("<" + "f" * len(props), *([float(k), float(k % 2), 0.0] + [0.0, 0.0, 1.0][:len(props) - 3]))
        if colors:
            body += bytes([200, 200, 200])
    for _ in range(faces):
        body += struct.pack("<Biii", 3, 0, 1, 2)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(("\n".join(header) + "\n").encode("ascii") + body)


def make_project(root, name, sessions, data_dir="pData_x", crlf=False):
    """sessions: list of (session_id, kind) with kind 'fused', 'preview' or 'missing'."""
    folder = Path(root) / name
    folder.mkdir(parents=True)
    lines = ["name: project", f"data_dir: {data_dir}", "combinations:", "  []", "sessions:"]
    lines += [f"  - {sid}" for sid, _ in sessions]
    lines.append("platform: windows")
    nl = "\r\n" if crlf else "\n"
    (folder / "project.obp").write_bytes((nl.join(lines) + nl).encode())
    (folder / data_dir / "result").mkdir(parents=True)
    for sid, kind in sessions:
        if kind == "missing":
            continue
        res = folder / sid / "result"
        res.mkdir(parents=True)
        write_ply(res / "model.ply", vertices=5, faces=0, colors=True)
        if kind == "fused":
            write_ply(res / "Fused.ply")
    return folder
