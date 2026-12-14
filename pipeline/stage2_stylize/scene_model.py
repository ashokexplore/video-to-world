"""Stage 2 result: theme-resolved boxes in world meters (Y-up). Exporter-agnostic."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pipeline.stage2_stylize.greedy_mesher import Box, greedy_mesh
from pipeline.stage2_stylize.theme_engine import Theme
from pipeline.stage2_stylize.voxelizer import VoxelGrid, majority_smooth


@dataclass
class StyledScene:
    theme: Theme
    voxel_size: float
    origin: np.ndarray
    shape: tuple[int, int, int]
    boxes: list[Box]
    occupancy: np.ndarray          # dense bool (nx,ny,nz) for spawn search etc.
    n_voxels: int
    stats: dict = field(default_factory=dict)
    viewpoint: np.ndarray | None = None  # camera position (m, world), if known

    def box_world_min_max(self, b: Box) -> tuple[np.ndarray, np.ndarray]:
        lo = self.origin + np.array(b.min) * self.voxel_size
        hi = self.origin + np.array(b.max) * self.voxel_size
        return lo, hi


FLOOR_FILL_RGB = (140, 130, 120)  # neutral warm grey, snapped to the theme palette


def _filled_footprint(cols: np.ndarray) -> np.ndarray:
    """Columns inside the convex hull of the scan's occupied columns (handles open C/U shapes)."""
    import cv2

    pts = np.argwhere(cols)
    if len(pts) < 3:
        return cols.copy()
    hull = cv2.convexHull(pts[:, ::-1].astype(np.int32))      # (x=k, y=i) image coords
    img = np.zeros(cols.shape, np.uint8)
    cv2.fillPoly(img, [hull], 1)
    return img.astype(bool) | cols


def fill_missing_floor(dense: np.ndarray, floor_label: int, min_coverage: float = 0.5) -> int:
    """Handheld pans often barely see the floor. If layer 0 covers < `min_coverage` of the
    room's footprint, fill its empty cells with `floor_label` so avatars have ground.
    Returns the number of voxels added (0 if the scan already has a floor)."""
    if dense.shape[1] == 0:
        return 0
    foot = _filled_footprint((dense != 0).any(axis=1))
    layer0 = dense[:, 0, :]
    if foot.sum() == 0 or (layer0 != 0)[foot].mean() >= min_coverage:
        return 0
    add = foot & (layer0 == 0)
    layer0[add] = floor_label
    return int(add.sum())


def stylize(grid: VoxelGrid, theme: Theme, fill_floor: bool = True) -> StyledScene:
    labels = theme.quantize(grid.colors)
    labels = majority_smooth(grid, labels, len(theme.palette), theme.color.smoothing_passes)
    dense = grid.dense_labels(labels)
    added = 0
    if fill_floor:
        floor_label = int(theme.quantize(np.array([FLOOR_FILL_RGB], np.uint8))[0]) + 1
        added = fill_missing_floor(dense, floor_label)
    boxes = greedy_mesh(dense)
    return StyledScene(
        theme=theme, voxel_size=grid.voxel_size, origin=grid.origin, shape=grid.shape,
        boxes=boxes, occupancy=dense != 0, n_voxels=len(grid),
        viewpoint=(np.array(grid.meta["camera_world_m"]) if "camera_world_m" in grid.meta else None),
        stats={"voxels": len(grid), "boxes": len(boxes),
               "reduction_ratio": round(len(grid) / max(1, len(boxes)), 2),
               "grid_shape": list(grid.shape), "voxel_size_m": grid.voxel_size,
               "floor_voxels_added": added},
    )
