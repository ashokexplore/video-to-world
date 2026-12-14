"""3D greedy meshing: partition same-label voxels into a small set of boxes.

Unlike surface greedy meshing (quads), block exporters need *solid* boxes, so this is a
volumetric partition: every occupied voxel is covered by exactly one box, no box
covers an empty voxel or a voxel of a different label, and boxes never overlap.

Expansion order is X, then Z, then Y: horizontal slabs merge first, which yields
large walkable floor/table parts and avoids thin vertical slivers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Box:
    min: tuple[int, int, int]    # inclusive voxel index
    size: tuple[int, int, int]   # extent in voxels (>= 1 each)
    label: int                   # palette index (0-based)

    @property
    def max(self) -> tuple[int, int, int]:  # exclusive
        return tuple(m + s for m, s in zip(self.min, self.size))

    @property
    def volume(self) -> int:
        return self.size[0] * self.size[1] * self.size[2]


def greedy_mesh(grid: np.ndarray) -> list[Box]:
    """``grid``: dense int array (nx,ny,nz), 0 = empty, k>0 = label k-1."""
    grid = np.asarray(grid)
    if grid.ndim != 3:
        raise ValueError("grid must be 3D")
    nx, ny, nz = grid.shape
    free = grid != 0  # voxels not yet assigned to a box
    boxes: list[Box] = []

    # Seeds in lexicographic (y, z, x) order so slabs start at their low corner.
    seeds = np.argwhere(free)
    order = np.lexsort((seeds[:, 0], seeds[:, 2], seeds[:, 1]))
    for x, y, z in seeds[order]:
        if not free[x, y, z]:
            continue
        lab = grid[x, y, z]
        match = lambda xs, ys, zs: bool(np.all(free[xs, ys, zs] & (grid[xs, ys, zs] == lab)))  # noqa: E731

        x1 = x + 1
        while x1 < nx and free[x1, y, z] and grid[x1, y, z] == lab:
            x1 += 1
        z1 = z + 1
        while z1 < nz and match(slice(x, x1), y, z1):
            z1 += 1
        y1 = y + 1
        while y1 < ny and match(slice(x, x1), y1, slice(z, z1)):
            y1 += 1

        free[x:x1, y:y1, z:z1] = False
        boxes.append(Box((int(x), int(y), int(z)),
                         (int(x1 - x), int(y1 - y), int(z1 - z)), int(lab) - 1))
    return boxes


def rasterize(boxes: list[Box], shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of greedy_mesh, for verification: (label grid, coverage count grid)."""
    labels = np.zeros(shape, np.int32)
    cover = np.zeros(shape, np.int32)
    for b in boxes:
        sl = tuple(slice(m, M) for m, M in zip(b.min, b.max))
        labels[sl] = b.label + 1
        cover[sl] += 1
    return labels, cover


def reduction_ratio(n_voxels: int, boxes: list[Box]) -> float:
    return n_voxels / max(1, len(boxes))
