"""Outdoor helpers: sky / window-frame masks and camera-height scale calibration."""
import numpy as np

from pipeline.common.pointcloud import PointCloud
from pipeline.stage1_reconstruct.depth_estimator import frame_occluder_mask, sky_mask
from pipeline.stage2_stylize.voxelizer import voxelize


def _street_image(h=120, w=200):
    rng = np.random.default_rng(0)
    img = np.full((h, w, 3), 235, np.uint8)                       # overcast sky
    img[50:] = rng.integers(60, 160, (h - 50, w, 3))               # textured houses/road
    return img


def test_sky_mask_takes_flat_bright_top_only():
    img = _street_image()
    m = sky_mask(img)
    assert m[:40].mean() > 0.95 and m[60:].mean() < 0.05


def test_frame_occluder_mask_finds_full_height_bar_not_short_poles():
    img = _street_image()
    img[:, 20:30] = 40            # window frame: top to bottom
    img[70:, 150:153] = 20        # sign pole: doesn't reach the top
    m = frame_occluder_mask(img)
    assert m[:, 22:28].all()
    assert not m[:, 140:160].any()


def test_camera_height_rescales_scene():
    # Camera-frame cloud (x right, y down, z forward): flat ground 3 m below the camera.
    xs, zs = np.meshgrid(np.linspace(-5, 5, 60), np.linspace(2, 12, 60))
    pts = np.stack([xs.ravel(), np.full(xs.size, 3.0), zs.ravel()], 1).astype(np.float32)
    wall = np.stack([xs.ravel(), np.linspace(-2, 3, xs.size), np.full(xs.size, 12.0)], 1)
    pc = PointCloud(np.vstack([pts, wall]).astype(np.float32),
                    np.full((2 * xs.size, 3), 128, np.uint8), frame="opencv_camera")
    g = voxelize(pc, 0.25, min_points=1, camera_height=1.5)
    assert abs(g.meta["camera_height_measured_m"] - 3.0) < 0.1
    assert abs(g.meta["scale_applied"] - 0.5) < 0.02
    assert abs(g.meta["camera_world_m"][1] - 1.5) < 0.3
