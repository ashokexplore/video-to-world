"""End-to-end CLI, caching, PLY round-trip, sampler and the real-backend geometry path."""

import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from pipeline.cli import app
from pipeline.common.coords import normalize_scene
from pipeline.common.pointcloud import PointCloud, read_ply, write_ply
from pipeline.stage1_reconstruct.depth_estimator import (
    CallableDepth, Intrinsics, MonoDepthFusionBackend, ReconConfig, get_backend)
from pipeline.stage1_reconstruct.sampler import sample_keyframes
from synthetic import camera_path, render

runner = CliRunner()


def test_ply_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    pc = PointCloud(rng.random((100, 3)), rng.integers(0, 255, (100, 3)).astype(np.uint8),
                    frame="z_up", meta={"source": "t"})
    back = read_ply(write_ply(tmp_path / "a.ply", pc))
    assert back.frame == "z_up" and back.meta["source"] == "t"
    assert np.allclose(back.points, pc.points) and np.array_equal(back.colors, pc.colors)


def test_cli_mock_end_to_end_and_cache(tmp_path):
    args = ["run", "--mock-scene", "--cache-dir", str(tmp_path / "cache"),
            "--out", str(tmp_path / "out" / "room.rbxlx")]
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output
    assert "mock room ->" in r.output
    for ext in (".rbxlx", ".glb", ".html", ".report.json"):
        assert (tmp_path / "out" / f"room{ext}").exists()
    report = json.loads((tmp_path / "out" / "room.report.json").read_text())
    assert report["rbxlx"]["spawn_on_floor"] and report["reduction_ratio"] > 10
    r2 = runner.invoke(app, args)
    assert "cache hit" in r2.output


def test_cli_default_output_is_glb_viewer_without_rbxlx(tmp_path):
    r = runner.invoke(app, ["run", "--mock-scene", "--cache-dir", str(tmp_path / "c"),
                            "--out", str(tmp_path / "o" / "room.glb")])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "o" / "room.glb").exists() and (tmp_path / "o" / "room.html").exists()
    assert not (tmp_path / "o" / "room.rbxlx").exists()
    report = json.loads((tmp_path / "o" / "room.report.json").read_text())
    assert report["theme"] == "toy_blocks" and report["blocks"] > 0 and "rbxlx" not in report


def test_glb_is_valid(tmp_path):
    import trimesh

    r = runner.invoke(app, ["run", "--mock-scene", "--cache-dir", str(tmp_path / "c"),
                            "--out", str(tmp_path / "s.rbxlx")])
    assert r.exit_code == 0, r.output
    m = trimesh.load(tmp_path / "s.glb", force="mesh")
    assert len(m.faces) > 0 and np.ptp(m.vertices[:, 1]) == pytest.approx(2.75, abs=0.3)


def test_stub_backends_fail_loudly():
    with pytest.raises(NotImplementedError):
        get_backend("dust3r").reconstruct([(0, np.zeros((4, 4, 3), np.uint8))], ReconConfig())
    with pytest.raises(ValueError):
        get_backend("nope")


# ---- real-backend geometry with oracle depth ------------------------------

K = Intrinsics.from_fov(320, 240, 65.0)
N = 8


@pytest.fixture(scope="module")
def synthetic_clip():
    poses = camera_path(N)
    frames = [render(p, K) for p in poses]
    return poses, frames


@pytest.mark.parametrize("fusion", ["points", "tsdf"])
def test_mono_depth_fusion_recovers_poses_and_floor(synthetic_clip, fusion):
    if fusion == "tsdf":
        pytest.importorskip("open3d")
    poses, frames = synthetic_clip
    depth_model = CallableDepth(lambda rgb, i: frames[i][1], name="oracle")
    be = MonoDepthFusionBackend(depth_model)
    pc = be.reconstruct([(i, f[0]) for i, f in enumerate(frames)],
                        ReconConfig(hfov_deg=65.0, fusion=fusion))
    assert pc.frame == "opencv_camera"
    assert len(pc.meta["frames_used"]) == N
    est = [np.array(p) for p in pc.meta["poses_cam_to_world"]]
    gt_rel = [np.linalg.inv(poses[0]) @ p for p in poses]
    err = max(np.linalg.norm(e[:3, 3] - g[:3, 3]) for e, g in zip(est, gt_rel))
    assert err < 0.05, f"VO drift {err:.3f} m"

    # Stage 2 normalization must find the floor and level it at y=0.
    pts, _ = normalize_scene(pc.points, pc.frame, align_ground=True)
    near_floor = np.abs(pts[:, 1]) < 0.05
    assert near_floor.mean() > 0.15
    assert np.percentile(pts[:, 1], 99) == pytest.approx(2.7, abs=0.15)  # ceiling height


def test_sampler_on_synthetic_video(tmp_path, synthetic_clip):
    _, frames = synthetic_clip
    path = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    assert vw.isOpened()
    for rgb, _ in frames:
        for _ in range(4):
            vw.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    vw.release()
    kfs = sample_keyframes(path, tmp_path / "frames", num_frames=6, max_width=160)
    assert len(kfs) == 6
    assert [k.index for k in kfs] == sorted(k.index for k in kfs)
    img = cv2.imread(str(tmp_path / "frames" / kfs[0].path))
    assert img.shape[1] == 160


def test_cli_real_path_with_oracle_depth(tmp_path, synthetic_clip, monkeypatch):
    """ingest -> reconstruct (VO + TSDF/points) -> cache -> export, on a synthetic .mp4.

    Depth Anything is swapped for an oracle so the test needs no weights/network.
    """
    import pipeline.stage1_reconstruct.depth_estimator as de

    _, frames = synthetic_clip
    repeat = 4
    video = tmp_path / "room.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for rgb, _ in frames:
        for _ in range(repeat):
            vw.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    vw.release()

    class OracleDA:
        DEFAULT_MODEL = "oracle"
        name = "oracle"

        def __init__(self, *a, **k):
            pass

        def predict(self, rgb, frame_index=None):
            return frames[frame_index // repeat][1]

    monkeypatch.setattr(de, "DepthAnythingV2", OracleDA)
    args = ["run", str(video), "--frames", str(N), "--max-width", "320", "--hfov", "65",
            "--cache-dir", str(tmp_path / "cache"), "--out", str(tmp_path / "out" / "room.rbxlx")]
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output
    report = json.loads((tmp_path / "out" / "room.report.json").read_text())
    assert report["blocks"] > 0
    assert report["rbxlx"]["spawn_on_floor"], report
    # Leveled room: ~2.7 m ceiling above the floor top (y=0).
    assert report["bounds_m"]["max"][1] == pytest.approx(2.7, abs=0.4)
    r2 = runner.invoke(app, args)
    assert r2.output.count("cache hit") >= 2  # frames + scene.ply reused
