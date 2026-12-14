"""Ray-cast renderer for a textured box room -> exact RGB + metric depth + poses.

Used to test the real reconstruction path (VO + fusion + ground alignment)
without model weights: depth comes from an oracle instead of Depth Anything.
"""

from __future__ import annotations

import numpy as np

from pipeline.stage1_reconstruct.depth_estimator import Intrinsics

ROOM = (6.0, 5.0, 2.7)  # Z-up world: x in [0,6], y in [0,5], z in [0,2.7]
# (axis, value, base color)
PLANES = [(2, 0.0, (150, 111, 70)), (1, 5.0, (92, 140, 190)),
          (0, 0.0, (226, 216, 196)), (0, 6.0, (200, 190, 170)), (2, 2.7, (240, 240, 240))]


def _noise(cells: np.ndarray) -> np.ndarray:
    c = cells.astype(np.uint64)
    h = c[..., 0] * np.uint64(374761393) + c[..., 1] * np.uint64(668265263) + c[..., 2] * np.uint64(2246822519)
    h = (h ^ (h >> np.uint64(13))) * np.uint64(1274126177)
    h = h ^ (h >> np.uint64(16))
    return ((h & np.uint64(0xFFFF)).astype(np.float32) / 65535.0)


def look_at_pose(eye, target) -> np.ndarray:
    """Camera->world 4x4 in an OpenCV camera convention (x right, y down, z fwd)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], 1)
    T[:3, 3] = eye
    return T


def render(pose: np.ndarray, K: Intrinsics) -> tuple[np.ndarray, np.ndarray]:
    v, u = np.mgrid[0:K.height, 0:K.width].astype(np.float64)
    d_cam = np.stack([(u + 0.5 - K.cx) / K.fx, (v + 0.5 - K.cy) / K.fy, np.ones_like(u)], -1)
    d = d_cam @ pose[:3, :3].T
    o = pose[:3, 3]
    best_t = np.full(u.shape, np.inf)
    rgb = np.zeros(u.shape + (3,), np.float32)
    for axis, val, col in PLANES:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (val - o[axis]) / d[..., axis]
        p = o + t[..., None] * d
        inside = (t > 0) & np.all((p >= -1e-6) & (p <= np.array(ROOM) + 1e-6), axis=-1)
        hit = inside & (t < best_t)
        best_t[hit] = t[hit]
        n = _noise(np.floor(p[hit] / 0.05).astype(np.int64))
        rgb[hit] = np.array(col, np.float32) * (0.55 + 0.45 * n[:, None])
    depth = np.where(np.isfinite(best_t), best_t, 0).astype(np.float32)  # z_cam == t since d_cam.z == 1
    return rgb.clip(0, 255).astype(np.uint8), depth


def camera_path(n: int) -> list[np.ndarray]:
    """Slow lateral dolly with a slight pan, like a handheld 5 s clip."""
    poses = []
    for i in range(n):
        s = i / max(1, n - 1)
        eye = (2.3 + 1.4 * s, 0.6, 1.5)
        target = (2.8 + 0.6 * s, 5.0, 0.6)
        poses.append(look_at_pose(eye, target))
    return poses
