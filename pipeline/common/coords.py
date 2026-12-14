"""Coordinate-system normalization.

Canonical frame for Stage 2 and every exporter is **glTF: right-handed, +Y up,
meters** (the optional .rbxlx exporter only rescales to its own units).

Supported source frames (all right-handed):
  * ``y_up``          - already canonical.
  * ``z_up``          - Open3D / robotics / Blender world: X right, Y forward, Z up.
  * ``opencv_camera`` - camera frame: X right, Y down, Z forward (into the scene).
"""

from __future__ import annotations

import numpy as np

# Rotation matrices R such that p_yup = R @ p_src. All have det = +1 (no mirroring).
_TO_Y_UP = {
    "y_up": np.eye(3),
    # Rotate -90 deg about X: (x, y, z) -> (x, z, -y)
    "z_up": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64),
    # Rotate 180 deg about X: (x, y, z) -> (x, -y, -z). Camera then looks down -Z,
    # which matches the glTF camera convention.
    "opencv_camera": np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64),
}


def rotation_to_y_up(frame: str) -> np.ndarray:
    try:
        return _TO_Y_UP[frame].copy()
    except KeyError as e:
        raise ValueError(f"unknown source frame {frame!r}") from e


def to_y_up(points: np.ndarray, frame: str) -> np.ndarray:
    return (np.asarray(points, dtype=np.float64) @ rotation_to_y_up(frame).T).astype(np.float32)


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector a to unit vector b (Rodrigues)."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        # 180 deg: rotate about any axis orthogonal to a.
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 0.0, 1.0])
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def fit_ground_plane(
    points: np.ndarray,
    max_tilt_deg: float = 35.0,
    dist_thresh: float = 0.03,
    iters: int = 400,
    seed: int = 0,
) -> tuple[np.ndarray, float] | None:
    """RANSAC for the dominant roughly-horizontal plane in a Y-up cloud.

    Returns (unit normal pointing +Y-ish, offset d) with n.p + d = 0, or None.
    Among candidate planes with good support we prefer the *lowest* one so a
    tabletop never wins over the floor.
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 50:
        return None
    rng = np.random.default_rng(seed)
    sample = pts if len(pts) <= 60_000 else pts[rng.choice(len(pts), 60_000, replace=False)]
    cos_tilt = np.cos(np.deg2rad(max_tilt_deg))
    cands: list[tuple[int, float, np.ndarray, float]] = []
    for _ in range(iters):
        p = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        if n[1] < 0:
            n = -n
        if n[1] < cos_tilt:
            continue
        d = -float(n @ p[0])
        inliers = int((np.abs(sample @ n + d) < dist_thresh).sum())
        height = -d  # plane height along its normal
        cands.append((inliers, height, n, d))
    if not cands:
        return None
    best = max(c[0] for c in cands)
    good = [c for c in cands if c[0] >= 0.5 * best]
    inl, _, n, d = min(good, key=lambda c: c[1])
    # Refine with least squares on inliers.
    mask = np.abs(sample @ n + d) < dist_thresh
    q = sample[mask]
    centroid = q.mean(axis=0)
    _, _, vt = np.linalg.svd(q - centroid, full_matrices=False)
    n2 = vt[-1]
    if n2[1] < 0:
        n2 = -n2
    return n2, -float(n2 @ centroid)


def _planar_normals(points: np.ndarray, cell: float = 0.10, min_pts: int = 12,
                    max_flatness: float = 0.05) -> np.ndarray:
    """Normals of locally planar patches: one PCA per `cell`-sized voxel (numpy only)."""
    key = np.floor(points / cell).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    m = len(cnt)
    mean = np.stack([np.bincount(inv, points[:, k], m) for k in range(3)], 1) / cnt[:, None]
    q = points - mean[inv]
    cov = np.empty((m, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            cov[:, a, b] = cov[:, b, a] = np.bincount(inv, q[:, a] * q[:, b], m)
    ok = cnt >= min_pts
    w, v = np.linalg.eigh(cov[ok])           # ascending eigenvalues
    flat = w[:, 0] < max_flatness * np.maximum(w[:, 1], 1e-12)
    return v[flat, :, 0]


def estimate_up_manhattan(points: np.ndarray, prior=(0.0, 1.0, 0.0), max_dev_deg: float = 45.0,
                          iters: int = 3000, seed: int = 0) -> np.ndarray | None:
    """Gravity 'up' for an indoor scan: the direction that makes the most surface patches
    either horizontal (floor, desk, ceiling) or vertical (walls, doors, cabinets).

    Works when the floor is barely visible (handheld pans), where a floor-plane fit alone
    latches onto whatever slanted patch is lowest. Returns None if the scan has too few
    planar patches.
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 200:
        return None
    N = _planar_normals(pts)
    if len(N) < 50:
        return None
    rng = np.random.default_rng(seed)
    prior = np.asarray(prior, np.float64) / np.linalg.norm(prior)
    cos_dev = np.cos(np.deg2rad(max_dev_deg))
    sub = N if len(N) <= 20_000 else N[rng.choice(len(N), 20_000, replace=False)]

    def score(u):
        c = np.abs(sub @ u)
        return float(((c > 0.97) | (c < 0.14)).mean())

    cands = [prior]
    for _ in range(iters):
        a, b = N[rng.integers(len(N), size=2)]
        cands.append(a)                       # a horizontal surface's normal
        u = np.cross(a, b)                    # two walls' common direction
        nu = np.linalg.norm(u)
        if nu > 0.5:
            cands.append(u / nu)
    best, best_s = None, -1.0
    for u in cands:
        if u @ prior < 0:
            u = -u
        if u @ prior < cos_dev:
            continue
        s = score(u)
        if s > best_s:
            best, best_s = u, s
    if best is None:
        return None
    # Refine: up is the direction most orthogonal to the wall normals (needs 2+ wall directions).
    walls = N[np.abs(N @ best) < 0.14]
    if len(walls) >= 30:
        w, v = np.linalg.eigh(walls.T @ walls)
        if w[0] < 0.2 * w[1]:
            u = v[:, 0] if v[:, 0] @ best > 0 else -v[:, 0]
            if u @ best > np.cos(np.deg2rad(5)):
                best = u
    return best / np.linalg.norm(best)


def _plausible_floor(points: np.ndarray, n: np.ndarray, d: float,
                     min_support: float = 0.03, max_below: float = 0.05) -> bool:
    h = points @ n + d
    return (np.abs(h) < 0.03).mean() >= min_support and (h < -0.05).mean() <= max_below


def normalize_scene(
    points: np.ndarray,
    frame: str,
    align_ground: bool = True,
    floor_percentile: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert to Y-up, optionally level the floor, put floor at y=0 and center XZ.

    Returns (points_yup_meters, 4x4 transform applied to source points).
    """
    R = rotation_to_y_up(frame)
    p = np.asarray(points, dtype=np.float64) @ R.T
    if align_ground:
        y = np.array([0.0, 1.0, 0.0])
        # 1) Coarse level from walls + horizontal surfaces (robust without a visible floor).
        up = estimate_up_manhattan(p)
        if up is not None:
            R_up = _rotation_between(up, y)
            p = p @ R_up.T
            R = R_up @ R
        # 2) Fine level on the floor, only if a believable floor exists near that up.
        plane = fit_ground_plane(p, max_tilt_deg=10.0 if up is not None else 35.0)
        if plane is not None and _plausible_floor(p, *plane):
            R_level = _rotation_between(plane[0], y)
            p = p @ R_level.T
            R = R_level @ R
    floor_y = np.percentile(p[:, 1], floor_percentile) if len(p) else 0.0
    xz_center = (p[:, [0, 2]].min(axis=0) + p[:, [0, 2]].max(axis=0)) / 2 if len(p) else np.zeros(2)
    t = np.array([-xz_center[0], -floor_y, -xz_center[1]])
    p = p + t
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return p.astype(np.float32), T
