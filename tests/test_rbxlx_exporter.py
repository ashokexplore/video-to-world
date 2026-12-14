import xml.etree.ElementTree as ET

import numpy as np
import pytest

from pipeline.common.coords import to_y_up
from pipeline.common.pointcloud import PointCloud
from pipeline.exporters.rbxlx_exporter import export_rbxlx
from pipeline.stage1_reconstruct.mock_generator import generate_mock_room
from pipeline.stage2_stylize.scene_model import stylize
from pipeline.stage2_stylize.theme_engine import MATERIALS, load_theme
from pipeline.stage2_stylize.voxelizer import voxelize


def _vec(el, tag, name):
    e = el.find(f"{tag}[@name='{name}']")
    assert e is not None, f"missing {tag} {name}"
    return np.array([float(e.find(k).text) for k in "XYZ"])


def _cframe(props):
    e = props.find("CoordinateFrame[@name='CFrame']")
    pos = np.array([float(e.find(k).text) for k in "XYZ"])
    rot = np.array([[float(e.find(f"R{i}{j}").text) for j in range(3)] for i in range(3)])
    return pos, rot


def _parts(root):
    return [it.find("Properties") for it in root.iter("Item") if it.get("class") == "Part"]


def _aabb(props):
    pos, _ = _cframe(props)
    size = _vec(props, "Vector3", "size")
    return pos - size / 2, pos + size / 2


@pytest.fixture(scope="module", params=["toy_blocks", "storybook_pastel"])
def place(request, tmp_path_factory):
    theme = load_theme(request.param)
    scene = stylize(voxelize(generate_mock_room(), theme.voxel_size_m), theme)
    out = tmp_path_factory.mktemp("rbx") / "scene.rbxlx"
    report = export_rbxlx(scene, out)
    return ET.parse(out).getroot(), report, theme


def test_xml_schema(place):
    root, report, theme = place
    assert root.tag == "roblox" and root.get("version") == "4"
    refs = [it.get("referent") for it in root.iter("Item")]
    assert len(refs) == len(set(refs)) and all(r.startswith("RBX") for r in refs)
    top = [it.get("class") for it in root.findall("Item")]
    assert "Workspace" in top and "Lighting" in top
    ws = root.find("Item[@class='Workspace']")
    cam_ref = ws.find("Properties/Ref[@name='CurrentCamera']").text
    assert cam_ref in refs
    parts = _parts(root)
    assert len(parts) == report["parts"] > 0
    valid_mats = set(MATERIALS.values())
    for p in parts:
        assert p.find("bool[@name='Anchored']").text == "true"
        assert (_vec(p, "Vector3", "size") > 0).all()
        assert int(p.find("token[@name='Material']").text) in valid_mats
        c = int(p.find("Color3uint8[@name='Color3uint8']").text)
        assert c >> 24 == 0xFF
        _, rot = _cframe(p)
        assert np.allclose(rot, np.eye(3))
    tech = root.find("Item[@class='Lighting']/Properties/token[@name='Technology']")
    assert tech is not None


def test_y_up_transform_and_scale(place):
    root, report, theme = place
    spm = theme.studs_per_meter
    boxes = [_aabb(p) for p in _parts(root)]
    lo = np.min([b[0] for b in boxes], axis=0)
    hi = np.max([b[1] for b in boxes], axis=0)
    # Mock room: 6 x 5 m footprint, 2.7 m tall, emitted Z-up -> must be Y-up here.
    height = hi[1] - 0.0  # floor top is y=0
    assert height == pytest.approx(2.7 * spm, abs=2 * theme.voxel_size_m * spm)
    assert hi[0] - lo[0] == pytest.approx(6.0 * spm, abs=2 * theme.voxel_size_m * spm)
    assert hi[2] - lo[2] == pytest.approx(5.0 * spm, abs=2 * theme.voxel_size_m * spm)
    # Floor surface at y=0 and nothing below one voxel.
    assert lo[1] == pytest.approx(-theme.voxel_size_m * spm)
    # The chair/table are above the floor, never below it.
    assert all(b[0][1] >= lo[1] - 1e-6 for b in boxes)
    # Open side of the scan (mock y=0 in Z-up) maps to +Z: back wall sits at min Z.
    back = [b for b in boxes if b[1][2] - b[0][2] <= theme.voxel_size_m * spm + 1e-6
            and b[1][0] - b[0][0] > 4 * spm]
    assert back and min(b[0][2] for b in back) == pytest.approx(lo[2])


def test_spawn_location_placement(place):
    root, report, theme = place
    spawns = [it for it in root.iter("Item") if it.get("class") == "SpawnLocation"]
    assert len(spawns) == 1
    sp = spawns[0].find("Properties")
    assert sp.find("bool[@name='Anchored']").text == "true"
    s_lo, s_hi = _aabb(sp)
    assert report["spawn_on_floor"]
    assert s_lo[1] == pytest.approx(0.0, abs=1e-6), "spawn pad must rest on the floor top (y=0)"
    clearance = theme.spawn.clearance_studs
    for p in _parts(root):
        lo, hi = _aabb(p)
        overlap = np.minimum(hi, s_hi) - np.maximum(lo, s_lo)
        assert not (overlap > 1e-6).all(), "spawn intersects a part"
        # Headroom: nothing in the column above the pad.
        above_lo, above_hi = s_lo.copy(), s_hi.copy()
        above_lo[1], above_hi[1] = s_hi[1], s_hi[1] + clearance
        ov = np.minimum(hi, above_hi) - np.maximum(lo, above_lo)
        assert not (ov > 1e-6).all(), "part blocks avatar headroom above spawn"
    # Something solid is directly under the pad.
    under = [p for p in _parts(root) if abs(_aabb(p)[1][1]) < 1e-6
             and (_aabb(p)[0][[0, 2]] <= s_lo[[0, 2]] + 1e-6).all()
             and (_aabb(p)[1][[0, 2]] >= s_lo[[0, 2]] - 1e-6).all()]
    assert under


@pytest.mark.parametrize("frame,up_vec", [
    ("z_up", (0, 0, 1)), ("opencv_camera", (0, -1, 0)), ("y_up", (0, 1, 0))])
def test_frame_conversions_map_up_to_plus_y(frame, up_vec):
    assert np.allclose(to_y_up(np.array([up_vec], float), frame), [[0, 1, 0]])


def test_tall_column_from_z_up_becomes_tall_part(tmp_path):
    z = np.linspace(0, 3.0, 400)
    pts = np.stack([np.zeros_like(z), np.zeros_like(z), z], 1)  # a 3 m pole, Z-up
    pc = PointCloud(pts, np.full((len(z), 3), 200, np.uint8), frame="z_up")
    theme = load_theme("toy_blocks")
    scene = stylize(voxelize(pc, 0.25, min_points=1), theme)
    export_rbxlx(scene, tmp_path / "pole.rbxlx")
    parts = _parts(ET.parse(tmp_path / "pole.rbxlx").getroot())
    assert len(parts) == 1
    size = _vec(parts[0], "Vector3", "size")
    assert size[1] == pytest.approx(13 * 0.25 * 4) and size[0] == size[2] == pytest.approx(1.0)
