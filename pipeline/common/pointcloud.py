"""Point cloud container + dependency-free PLY I/O with a JSON sidecar for metadata.

The sidecar (``scene.meta.json``) is the contract between Stage 1 and Stage 2: it
records which coordinate frame the points are in, so Stage 2 can normalize to
the Y-up output frame without guessing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Frames Stage 1 may emit. See pipeline/common/coords.py for the transforms.
FRAMES = ("y_up", "z_up", "opencv_camera")


@dataclass
class PointCloud:
    points: np.ndarray  # (N, 3) float32, meters
    colors: np.ndarray  # (N, 3) uint8 sRGB
    frame: str = "y_up"
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.points = np.ascontiguousarray(self.points, dtype=np.float32).reshape(-1, 3)
        colors = np.asarray(self.colors)
        if colors.dtype != np.uint8:
            # Accept float colors in [0, 1].
            colors = np.clip(np.round(colors * 255.0), 0, 255).astype(np.uint8)
        self.colors = np.ascontiguousarray(colors).reshape(-1, 3)
        if len(self.points) != len(self.colors):
            raise ValueError("points and colors length mismatch")
        if self.frame not in FRAMES:
            raise ValueError(f"unknown frame {self.frame!r}; expected one of {FRAMES}")

    def __len__(self) -> int:
        return len(self.points)


def meta_path_for(ply_path: Path) -> Path:
    return ply_path.with_suffix(".meta.json")


def write_ply(path: str | Path, pc: PointCloud) -> Path:
    """Write binary little-endian PLY (x,y,z float32 + r,g,b uchar) and a meta sidecar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(pc)
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                      ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    arr = np.empty(n, dtype=dtype)
    arr["x"], arr["y"], arr["z"] = pc.points.T
    arr["red"], arr["green"], arr["blue"] = pc.colors.T
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"comment frame={pc.frame}\ncomment units=meters\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(arr.tobytes())
    meta = {"frame": pc.frame, "units": "meters", "num_points": n, **pc.meta}
    meta_path_for(path).write_text(json.dumps(meta, indent=2, default=str))
    return path


_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def read_ply(path: str | Path) -> PointCloud:
    """Read a vertex-only PLY (ours, Open3D's, or most others). Falls back to trimesh."""
    path = Path(path)
    with open(path, "rb") as f:
        raw = f.read()
    end = raw.find(b"end_header")
    if not raw.startswith(b"ply") or end < 0:
        raise ValueError(f"{path} is not a PLY file")
    body_start = raw.index(b"\n", end) + 1
    header = raw[:body_start].decode("ascii", errors="replace").splitlines()

    fmt, frame, props, n_vertex, in_vertex, other_before = None, None, [], 0, False, False
    for line in header:
        tok = line.split()
        if not tok:
            continue
        if tok[0] == "format":
            fmt = tok[1]
        elif tok[0] == "comment" and tok[1].startswith("frame="):
            frame = tok[1].split("=", 1)[1]
        elif tok[0] == "element":
            in_vertex = tok[1] == "vertex"
            if in_vertex:
                n_vertex = int(tok[2])
            elif n_vertex == 0:
                other_before = True
        elif tok[0] == "property" and in_vertex:
            if tok[1] == "list":
                return _read_with_trimesh(path, frame)
            props.append((tok[2], _PLY_TYPES[tok[1]]))

    if other_before or fmt not in ("binary_little_endian", "ascii"):
        return _read_with_trimesh(path, frame)

    if fmt == "ascii":
        rows = np.loadtxt(raw[body_start:].decode().splitlines()[:n_vertex], ndmin=2)
        data = {name: rows[:, i] for i, (name, _) in enumerate(props)}
    else:
        dtype = np.dtype([(name, "<" + t) for name, t in props])
        arr = np.frombuffer(raw, dtype=dtype, count=n_vertex, offset=body_start)
        data = {name: arr[name] for name, _ in props}

    pts = np.stack([data["x"], data["y"], data["z"]], axis=1)
    cols = _extract_colors(data, n_vertex)
    meta = _load_meta(path)
    frame = meta.pop("frame", None) or frame or "y_up"
    meta.pop("units", None)
    meta.pop("num_points", None)
    return PointCloud(pts, cols, frame=frame, meta=meta)


def _extract_colors(data: dict[str, np.ndarray], n: int) -> np.ndarray:
    for keys in (("red", "green", "blue"), ("r", "g", "b"), ("diffuse_red", "diffuse_green", "diffuse_blue")):
        if all(k in data for k in keys):
            c = np.stack([data[k] for k in keys], axis=1)
            if c.dtype.kind == "f":
                c = np.clip(np.round(c * 255.0), 0, 255)
            return c.astype(np.uint8)
    return np.full((n, 3), 200, dtype=np.uint8)


def _load_meta(path: Path) -> dict[str, Any]:
    mp = meta_path_for(path)
    return json.loads(mp.read_text()) if mp.exists() else {}


def _read_with_trimesh(path: Path, frame: str | None) -> PointCloud:
    import trimesh

    geom = trimesh.load(path, process=False)
    pts = np.asarray(geom.vertices)
    try:
        cols = np.asarray(geom.visual.vertex_colors)[:, :3]
    except Exception:
        cols = np.full((len(pts), 3), 200, dtype=np.uint8)
    meta = _load_meta(path)
    frame = meta.pop("frame", None) or frame or "y_up"
    return PointCloud(pts, cols, frame=frame, meta=meta)
