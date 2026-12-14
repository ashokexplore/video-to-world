"""Photo mode: per-frame textured depth surfaces, ownership, backdrop, unlit .glb."""

import json
import struct

import numpy as np

from pipeline.exporters.glb_exporter import export_photo_glb
from pipeline.stage2_stylize.photo_mesh import build_photo_scene

W, H, F = 64, 48, 50.0


def _views(n=3, step_m=1.0, wall_z=10.0):
    """Camera walking forward toward a flat wall; sky in the top quarter."""
    imgs = np.zeros((n, H, W, 3), np.uint8)
    imgs[..., 0] = np.arange(W)[None, None, :] * 4          # a texture gradient
    depths = np.zeros((n, H, W), np.float32)
    sky = np.zeros((n, H, W), bool)
    poses = np.repeat(np.eye(4)[None], n, axis=0)
    for i in range(n):
        poses[i, 2, 3] = i * step_m
        depths[i] = wall_z - i * step_m
        sky[i, : H // 4] = True
        depths[i, : H // 4] = 0
    return {"images": imgs, "depths": depths.astype(np.float16), "sky": sky, "poses": poses,
            "frames": np.arange(n) * 10, "K": np.array([F, F, W / 2, H / 2])}


def _scene(**kw):
    T = np.diag([1.0, -1.0, -1.0, 1.0])          # OpenCV camera -> Y-up (as normalize_scene)
    return build_photo_scene(_views(**kw), T, scale=1.0, step=4)


def test_patches_textured_and_owned_by_closest_frame():
    sc = _scene()
    back, *rest = sc.patches
    assert back.frame == 0 and len(back.faces) > 0
    # The wall is seen by all frames; the last (closest) frame should own most of it.
    owned = {p.frame: len(p.faces) for p in rest}
    assert owned.get(20, 0) > owned.get(10, 0)
    for p in sc.patches:
        assert p.uvs.min() >= 0 and p.uvs.max() <= 1
        assert p.faces.max() < len(p.vertices)
    assert np.allclose(sc.forward, [0, 0, -1], atol=1e-6)   # looking down -Z in Y-up world
    assert sc.stats["focus_m"] > 0


def test_floater_is_carved():
    v = _views(n=3)
    # Frame 0 alone puts a blob 4 m in front of the wall: the other frames see the wall there.
    d = v["depths"].astype(np.float32)
    d[0, 30:40, 28:36] = 6.0
    v["depths"] = d.astype(np.float16)
    T = np.diag([1.0, -1.0, -1.0, 1.0])
    sc = build_photo_scene(v, T, step=2)
    frame0 = [p for p in sc.patches[1:] if p.frame == 0]
    near = [p for p in frame0 if (np.abs(p.vertices[:, 2] + 6.0) < 0.5).any()]
    assert not near, "floater from frame 0 survived carving"


def test_glb_unlit_and_unique_names(tmp_path):
    sc = _scene()
    out = export_photo_glb(sc, tmp_path / "p.glb")
    b = out.read_bytes()
    jlen = struct.unpack_from("<I", b, 12)[0]
    doc = json.loads(b[20:20 + jlen])
    assert "KHR_materials_unlit" in doc["extensionsUsed"]
    assert all("KHR_materials_unlit" in m["extensions"] for m in doc["materials"])
    names = [m["name"] for m in doc["meshes"]]
    assert len(names) == len(set(names)) == len(sc.patches)   # backdrop not overwritten
    assert all(img.get("mimeType") == "image/jpeg" for img in doc["images"])
