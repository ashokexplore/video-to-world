"""Point cloud -> sparse colored voxel grid in the canonical Y-up frame.

World convention after voxelization (shared by all exporters, in meters):
  * +Y up, right-handed.
  * The top face of the lowest voxel layer (the floor) sits exactly at y = 0.
  * The occupied footprint is centered on x = z = 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pipeline.common.coords import normalize_scene
from pipeline.common.pointcloud import PointCloud


@dataclass
class VoxelGrid:
    voxel_size: float                 # meters
    origin: np.ndarray                # (3,) world position (m) of grid corner (0,0,0)
    shape: tuple[int, int, int]       # (nx, ny, nz)
    indices: np.ndarray               # (M, 3) int32 occupied voxel indices
    colors: np.ndarray                # (M, 3) uint8 mean color per voxel
    counts: np.ndarray                # (M,) points per voxel
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.indices)

    def dense_labels(self, labels: np.ndarray, dtype=np.int16) -> np.ndarray:
        """Dense (nx,ny,nz) array: 0 = empty, otherwise labels[i] + 1."""
        grid = np.zeros(self.shape, dtype=dtype)
        i = self.indices
        grid[i[:, 0], i[:, 1], i[:, 2]] = np.asarray(labels) + 1
        return grid

    def index_to_world(self, idx: np.ndarray) -> np.ndarray:
        return self.origin + np.asarray(idx, np.float64) * self.voxel_size


def _camera_height_over_local_ground(pts: np.ndarray, T: np.ndarray, poses, radius: float = 12.0,
                                     low_fraction: float = 0.3) -> float | None:
    """Median camera height above the ground *near the camera path*.

    The scene-wide floor fit prefers the lowest large plane, which for a walk toward a house
    is distant ground that monocular depth bends ~2 m lower than the lawn underfoot. The
    ground you actually walked on is the right reference for a hand-held camera height.
    """
    from pipeline.common.coords import fit_ground_plane

    if not poses:
        return None
    cams = np.array([T[:3, :3] @ np.asarray(q)[:3, 3] + T[:3, 3] for q in poses])
    step = max(1, len(cams) // 8)
    sub = pts if len(pts) <= 400_000 else pts[np.random.default_rng(0).choice(len(pts), 400_000, replace=False)]
    d = np.min(np.linalg.norm(sub[:, None, [0, 2]] - cams[None, ::step, [0, 2]], axis=2), axis=1)
    near = sub[d < radius]
    if len(near) < 500:
        return None
    low = near[near[:, 1] < np.percentile(near[:, 1], low_fraction * 100)]
    plane = fit_ground_plane(low, max_tilt_deg=15.0)
    if plane is None:
        return None
    n, c = plane
    h = float(np.median(cams @ n + c))
    return h if h > 0.05 else None


def level_and_scale(pc: PointCloud, align_ground: bool | None = None,
                    camera_height: float | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Source points -> leveled Y-up meters (ground at y=0), optionally rescaled so the
    camera sits ``camera_height`` m above the ground near its path.

    Returns (points, T, scale_info): world = scale_info.get("scale_applied", 1) * (T @ src).
    """
    if align_ground is None:
        align_ground = pc.frame == "opencv_camera" or bool(pc.meta.get("needs_ground_alignment"))
    pts, T = normalize_scene(pc.points, pc.frame, align_ground=align_ground)
    if len(pts) == 0:
        raise ValueError("empty point cloud")
    scale_info = {}
    if camera_height is not None:
        if pc.frame != "opencv_camera":
            raise ValueError("camera_height needs a camera-frame reconstruction")
        measured = _camera_height_over_local_ground(pts, T, pc.meta.get("poses_cam_to_world"))
        if measured is None:
            measured = float(T[1, 3])        # camera 0 is the source origin -> y after T
        if measured <= 0.05:
            raise ValueError(f"camera is {measured:.2f} m above the fitted ground; "
                             "can't calibrate scale from camera height")
        s = camera_height / measured
        pts = pts * np.float32(s)
        scale_info = {"camera_height_measured_m": round(measured, 3),
                      "camera_height_target_m": camera_height, "scale_applied": round(s, 4)}

    return pts, T, scale_info


def voxelize(
    pc: PointCloud,
    voxel_size: float = 0.25,
    min_points: int = 3,
    align_ground: bool | None = None,
    max_dim: int = 512,
    camera_height: float | None = None,
    clear_radius: float = 0.0,
) -> VoxelGrid:
    """Quantize points into voxels; voxels with < ``min_points`` are dropped as noise.

    ``align_ground`` defaults to True for real reconstructions (camera frame) and
    False for frames that are already gravity-aligned (mock z_up / y_up).

    ``camera_height`` (meters): rescale the whole scene so the first camera sits this high
    above the leveled ground. Monocular metric depth can be off by 2-3x (fog, rain, unusual
    lenses); a known phone height is a reliable absolute scale. Camera-frame clouds only.
    """
    if voxel_size <= 0:
        raise ValueError("voxel_size must be > 0")
    if align_ground is None:
        align_ground = pc.frame == "opencv_camera" or bool(pc.meta.get("needs_ground_alignment"))
    pts, T, scale_info = level_and_scale(pc, align_ground, camera_height)

    if clear_radius > 0 and pc.frame == "opencv_camera":
        # Drop geometry within `clear_radius` m (horizontally) of where the camera stood:
        # window frames / railings filmed through, and room for the avatar to stand.
        cam = T[:3, 3] * scale_info.get("scale_applied", 1.0)
        far = np.linalg.norm(pts[:, [0, 2]] - cam[[0, 2]], axis=1) >= clear_radius
        pts, colors = pts[far], pc.colors[far]
    else:
        colors = pc.colors
    if len(pts) == 0:
        raise ValueError("clear_radius removed every point")

    lo = pts.min(axis=0).astype(np.float64)
    ijk = np.floor((pts - lo) / voxel_size).astype(np.int64)
    shape = ijk.max(axis=0) + 1
    if (shape > max_dim).any():
        raise ValueError(
            f"grid {tuple(shape)} exceeds max_dim={max_dim}; increase voxel_size "
            f"(scene extent {np.ptp(pts, axis=0).round(2)} m)")

    lin = np.ravel_multi_index(ijk.T, shape)
    uniq, inv, counts = np.unique(lin, return_inverse=True, return_counts=True)
    csum = np.zeros((len(uniq), 3), np.float64)
    np.add.at(csum, inv, colors.astype(np.float64))
    keep = counts >= min_points
    uniq, counts, csum = uniq[keep], counts[keep], csum[keep]
    if len(uniq) == 0:
        raise ValueError("no voxel reached min_points; lower min_points or voxel_size")
    mean = np.clip(np.round(csum / counts[:, None]), 0, 255).astype(np.uint8)
    idx = np.stack(np.unravel_index(uniq, shape), axis=1)

    # Re-tighten the grid to surviving voxels.
    mn = idx.min(axis=0)
    idx = (idx - mn).astype(np.int32)
    shape = tuple(int(s) for s in idx.max(axis=0) + 1)

    # World origin: floor layer top at y=0, XZ footprint centered.
    origin = np.array([-shape[0] * voxel_size / 2, -voxel_size, -shape[2] * voxel_size / 2])
    # Where the (first) camera stood, in the same world frame as the voxels.
    cam_src = T[:3, 3] * (scale_info.get("scale_applied", 1.0))
    cam_world = cam_src - lo - mn * voxel_size + origin
    return VoxelGrid(
        voxel_size=voxel_size, origin=origin, shape=shape, indices=idx, colors=mean,
        counts=counts.astype(np.int32),
        meta={"source_frame": pc.frame, "ground_aligned": align_ground,
              "source_to_yup": T.tolist(), **scale_info,
              "camera_world_m": [round(float(v), 3) for v in cam_world], **pc.meta},
    )


def majority_smooth(grid: VoxelGrid, labels: np.ndarray, n_labels: int, passes: int = 1) -> np.ndarray:
    """3x3x3 majority vote over occupied neighbours; reduces speckle -> bigger merges."""
    labels = np.asarray(labels, np.int64).copy()
    if passes <= 0 or len(labels) == 0:
        return labels
    i = grid.indices.astype(np.int64)
    pad = np.pad(np.zeros(grid.shape, np.int16), 1)
    for _ in range(passes):
        pad[:] = 0
        pad[i[:, 0] + 1, i[:, 1] + 1, i[:, 2] + 1] = labels + 1
        votes = np.zeros((len(labels), n_labels + 1), np.int32)
        rows = np.arange(len(labels))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    nb = pad[i[:, 0] + 1 + dx, i[:, 1] + 1 + dy, i[:, 2] + 1 + dz]
                    np.add.at(votes, (rows, nb), 1)
        votes[:, 0] = 0
        votes[rows, labels + 1] += 1  # tie-break toward current label
        labels = votes.argmax(axis=1) - 1
    return labels
