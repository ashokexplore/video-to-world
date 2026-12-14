"""Synthetic room point cloud for instant pipeline testing (no video, no weights).

Emitted in the **Z-up** frame (Open3D/robotics convention) on purpose, so every
run of the mock path also exercises Stage 2's coordinate normalization.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pipeline.common.pointcloud import PointCloud, write_ply

# Colors (sRGB uint8)
FLOOR = (150, 111, 70)
WALL = (226, 216, 196)
ACCENT_WALL = (92, 140, 190)
TABLE = (96, 64, 40)
CHAIR = (190, 45, 45)


def _sample_face(origin, u, v, spacing, rng, jitter):
    nu = max(2, int(np.ceil(np.linalg.norm(u) / spacing)) + 1)
    nv = max(2, int(np.ceil(np.linalg.norm(v) / spacing)) + 1)
    a, b = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
    pts = origin + a.reshape(-1, 1) * u + b.reshape(-1, 1) * v
    if jitter:
        pts = pts + rng.normal(0, jitter, pts.shape)
    return pts


def sample_box_surface(lo, hi, spacing, rng, jitter=0.0, faces="all"):
    """Points on the surface of an axis-aligned box (Z-up). ``faces`` may exclude e.g. bottom."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    dx, dy, dz = hi - lo
    X, Y, Z = np.array([dx, 0, 0]), np.array([0, dy, 0]), np.array([0, 0, dz])
    spec = {
        "bottom": (lo, X, Y), "top": (lo + Z, X, Y),
        "front": (lo, X, Z), "back": (lo + Y, X, Z),
        "left": (lo, Y, Z), "right": (lo + X, Y, Z),
    }
    keep = spec.keys() if faces == "all" else faces
    return np.concatenate([_sample_face(*spec[k], spacing, rng, jitter) for k in keep])


def _colored(pts, rgb, rng, noise=8.0):
    c = np.clip(np.asarray(rgb, float) + rng.normal(0, noise, (len(pts), 3)), 0, 255)
    return pts, c.astype(np.uint8)


def generate_mock_room(
    width: float = 6.0,
    depth: float = 5.0,
    height: float = 2.7,
    spacing: float = 0.025,
    seed: int = 7,
) -> PointCloud:
    """Floor, 3 walls (one open side, like a real handheld scan), a table and a chair."""
    rng = np.random.default_rng(seed)
    parts: list[tuple[np.ndarray, np.ndarray]] = []
    w, d, h, t = width, depth, height, 0.1  # t = wall/floor thickness

    def add(lo, hi, rgb, faces="all", noise=8.0):
        pts = sample_box_surface(lo, hi, spacing, rng, jitter=0.004, faces=faces)
        parts.append(_colored(pts, rgb, rng, noise))

    # Floor slab (top face only - that's what a camera sees).
    add((0, 0, -t), (w, d, 0), FLOOR, faces=["top"])
    # Back wall (accent), left and right walls; the +Y... front side stays open.
    add((0, d, 0), (w, d + t, h), ACCENT_WALL, faces=["front"])
    add((-t, 0, 0), (0, d, h), WALL, faces=["right"])
    add((w, 0, 0), (w + t, d, h), WALL, faces=["left"])

    # Table: 1.4 x 0.8 top at 0.75 m, 4 legs.
    tx, ty = 2.6, 2.8
    add((tx, ty, 0.71), (tx + 1.4, ty + 0.8, 0.75), TABLE)
    for lx, ly in [(tx, ty), (tx + 1.34, ty), (tx, ty + 0.74), (tx + 1.34, ty + 0.74)]:
        add((lx, ly, 0), (lx + 0.06, ly + 0.06, 0.71), TABLE, faces=["front", "back", "left", "right"])

    # Chair: 0.45 seat at 0.45 m, backrest, 4 legs.
    cx, cy = 3.1, 2.0
    add((cx, cy, 0.42), (cx + 0.45, cy + 0.45, 0.47), CHAIR)
    add((cx, cy - 0.05, 0.47), (cx + 0.45, cy, 1.0), CHAIR)
    for lx, ly in [(cx, cy), (cx + 0.41, cy), (cx, cy + 0.41), (cx + 0.41, cy + 0.41)]:
        add((lx, ly, 0), (lx + 0.04, ly + 0.04, 0.42), CHAIR, faces=["front", "back", "left", "right"])

    pts = np.concatenate([p for p, _ in parts]).astype(np.float32)
    cols = np.concatenate([c for _, c in parts])
    return PointCloud(pts, cols, frame="z_up", meta={"source": "mock_room", "seed": seed})


def write_mock_scene(out_path: str | Path, **kwargs) -> Path:
    return write_ply(out_path, generate_mock_room(**kwargs))
