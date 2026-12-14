import numpy as np
import pytest

from pipeline.stage1_reconstruct.mock_generator import generate_mock_room
from pipeline.stage2_stylize.greedy_mesher import Box, greedy_mesh, rasterize, reduction_ratio
from pipeline.stage2_stylize.scene_model import stylize
from pipeline.stage2_stylize.theme_engine import load_theme
from pipeline.stage2_stylize.voxelizer import voxelize


def assert_exact_partition(grid: np.ndarray, boxes: list[Box]):
    labels, cover = rasterize(boxes, grid.shape)
    assert cover.max() <= 1, "boxes overlap"
    assert np.array_equal(cover > 0, grid != 0), "missing or extra voxels"
    assert np.array_equal(labels, grid), "box label differs from voxel label"
    assert all(min(b.size) >= 1 for b in boxes)


def test_solid_block_is_one_box():
    g = np.ones((7, 3, 5), np.int16)
    boxes = greedy_mesh(g)
    assert boxes == [Box((0, 0, 0), (7, 3, 5), 0)]


def test_two_colors_never_merge():
    g = np.ones((4, 2, 4), np.int16)
    g[2:] = 2
    boxes = greedy_mesh(g)
    assert len(boxes) == 2
    assert {b.label for b in boxes} == {0, 1}
    assert_exact_partition(g, boxes)


def test_empty_grid():
    assert greedy_mesh(np.zeros((3, 3, 3), np.int16)) == []


def test_l_shape_and_holes():
    g = np.zeros((6, 4, 6), np.int16)
    g[:, 0, :] = 1          # floor
    g[0, :, :] = 1          # wall
    g[3, 1:3, 3] = 2        # pillar, other color
    g[2, 0, 2] = 0          # hole in floor
    boxes = greedy_mesh(g)
    assert_exact_partition(g, boxes)
    assert len(boxes) < (g != 0).sum() / 4


@pytest.mark.parametrize("seed", range(8))
def test_random_grids_exact_partition(seed):
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 4, size=rng.integers(1, 14, size=3)).astype(np.int16)
    # Make it blobby so merges actually happen.
    g[g == 3] = 1
    assert_exact_partition(g, greedy_mesh(g))


def test_mock_room_reduction_ratio():
    theme = load_theme("toy_blocks")
    grid = voxelize(generate_mock_room(), theme.voxel_size_m)
    scene = stylize(grid, theme)
    dense = grid.dense_labels(np.zeros(len(grid), int))  # occupancy only
    assert_exact_partition(scene.occupancy.astype(np.int16) * 1, [
        Box(b.min, b.size, 0) for b in scene.boxes])
    ratio = reduction_ratio(len(grid), scene.boxes)
    assert ratio >= 10, f"expected big merges on a clean room, got x{ratio:.1f}"
    assert len(scene.boxes) < 200
    assert dense.shape == scene.occupancy.shape


def test_fill_missing_floor_only_when_floor_absent():
    from pipeline.stage2_stylize.scene_model import fill_missing_floor

    walls = np.zeros((10, 5, 10), np.int16)
    walls[0, 1:, :] = walls[9, 1:, :] = walls[:, 1:, 0] = 3   # U of walls, no floor
    added = fill_missing_floor(walls, floor_label=7)
    assert added > 0 and (walls[:, 0, :] == 7).sum() == added
    assert walls[5, 0, 5] == 7                                   # interior got floor

    room = np.zeros((10, 5, 10), np.int16)
    room[:, 0, :] = 2                                            # real floor present
    room[0, 1:, :] = 3
    assert fill_missing_floor(room, floor_label=7) == 0
    assert (room[:, 0, :] == 2).all()
