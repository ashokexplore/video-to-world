"""Serialize a StyledScene into a Roblox XML place (.rbxlx, format version 4).

Format reference: https://dom.rojo.space/xml.html. Notes / assumptions:
  * BasePart.Size is serialized under the legacy property name ``size``.
  * Colors use ``Color3uint8`` (0xFFRRGGBB), enums are ``token`` integers.
  * Geometry arrives in meters, Y-up, right-handed (== Roblox axes); the only
    transform here is uniform scaling by ``studs_per_meter``.
"""

from __future__ import annotations

import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.stage2_stylize.scene_model import StyledScene
from pipeline.stage2_stylize.theme_engine import MATERIALS, SURFACES, TECHNOLOGIES


@dataclass
class SpawnPlacement:
    position_studs: np.ndarray  # center of the SpawnLocation pad
    on_floor: bool              # False = fallback placement above the scene


# ---- XML helpers -----------------------------------------------------------

def _f(v: float) -> str:
    return format(float(v), ".7g")


def _ref() -> str:
    return "RBX" + uuid.uuid4().hex.upper()


def _item(parent: ET.Element, cls: str) -> tuple[ET.Element, ET.Element]:
    it = ET.SubElement(parent, "Item", {"class": cls, "referent": _ref()})
    return it, ET.SubElement(it, "Properties")


def _prop(props: ET.Element, tag: str, name: str, text: str) -> ET.Element:
    e = ET.SubElement(props, tag, {"name": name})
    e.text = text
    return e


def _string(p, name, v):
    _prop(p, "string", name, v)


def _bool(p, name, v):
    _prop(p, "bool", name, "true" if v else "false")


def _float(p, name, v):
    _prop(p, "float", name, _f(v))


def _token(p, name, v: int):
    _prop(p, "token", name, str(int(v)))


def _color3uint8(p, name, rgb):
    r, g, b = (int(c) for c in rgb)
    _prop(p, "Color3uint8", name, str(0xFF000000 | (r << 16) | (g << 8) | b))


def _color3(p, name, rgb):
    e = ET.SubElement(p, "Color3", {"name": name})
    for k, c in zip("RGB", rgb):
        ET.SubElement(e, k).text = _f(c / 255.0)


def _vector3(p, name, xyz):
    e = ET.SubElement(p, "Vector3", {"name": name})
    for k, c in zip("XYZ", xyz):
        ET.SubElement(e, k).text = _f(c)


def _cframe(p, name, pos, rot=None):
    rot = np.eye(3) if rot is None else np.asarray(rot)
    e = ET.SubElement(p, "CoordinateFrame", {"name": name})
    for k, c in zip("XYZ", pos):
        ET.SubElement(e, k).text = _f(c)
    for i in range(3):
        for j in range(3):
            ET.SubElement(e, f"R{i}{j}").text = _f(rot[i, j])


# ---- spawn placement -------------------------------------------------------

def find_spawn(scene: StyledScene, studs_per_meter: float, max_ground_layer: int = 2) -> SpawnPlacement:
    """Pick a ground-level spot with free headroom for an R15 avatar.

    A column's ground is its highest solid voxel within the lowest ``max_ground_layer + 1``
    layers (rooms: a flat layer 0; streets: ground that undulates a little). A spawn
    footprint is valid if every column in it has ground, the ground varies by at most one
    layer, and ``clearance_studs`` above it is empty. Prefer the spot nearest the camera
    viewpoint (outdoor scans), else nearest the ground's center of mass.
    """
    import cv2

    sp = scene.theme.spawn
    vs = scene.voxel_size
    vs_studs = vs * studs_per_meter
    occ = scene.occupancy
    nx, ny, nz = occ.shape
    k = int(np.ceil((sp.clearance_studs + sp.size_studs[1]) / vs_studs))
    G = min(max_ground_layer, ny - 1)
    low = occ[:, :G + 1, :]
    has_ground = low.any(axis=1)
    gl = np.where(has_ground, G - np.argmax(low[:, ::-1, :], axis=1), -1)   # highest solid low layer
    ok = has_ground.copy()
    for g in range(G + 1):
        sel = gl == g
        if sel.any():
            head = occ[:, g + 1:g + 1 + k, :].any(axis=1)
            ok &= ~(sel & head)
    fx = max(1, int(np.ceil(sp.size_studs[0] / vs_studs)))
    fz = max(1, int(np.ceil(sp.size_studs[2] / vs_studs)))
    cand = np.empty((0, 2), int)
    if nx >= fx and nz >= fz:
        s_ = np.pad(ok.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        win = s_[fx:, fz:] - s_[:-fx, fz:] - s_[fx:, :-fz] + s_[:-fx, :-fz]
        kern = np.ones((fx, fz), np.uint8)
        glf = gl.astype(np.float32)
        gmax = cv2.dilate(glf, kern, anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)
        gmin = cv2.erode(glf, kern, anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)
        flat = (gmax - gmin)[:nx - fx + 1, :nz - fz + 1] <= 1
        cand = np.argwhere((win == fx * fz) & flat)

    if len(cand):
        centers = cand + np.array([fx, fz]) / 2.0
        vp = getattr(scene, "viewpoint", None)
        if vp is not None:
            target = (np.array([vp[0], vp[2]]) - scene.origin[[0, 2]]) / vs
        else:
            target = np.argwhere(has_ground).mean(axis=0)
        i = int(np.argmin(((centers - target) ** 2).sum(1)))
        cx, cz = cand[i]
        top_layer = int(gl[cx:cx + fx, cz:cz + fz].max())
        best = centers[i]
        x = scene.origin[0] + best[0] * vs
        z = scene.origin[2] + best[1] * vs
        y_top_m = scene.origin[1] + (top_layer + 1) * vs
        pos = np.array([x, y_top_m, z]) * studs_per_meter + [0, sp.size_studs[1] / 2, 0]
        return SpawnPlacement(pos, True)

    top = scene.origin[1] + scene.shape[1] * vs
    pos = np.array([0.0, top * studs_per_meter + sp.size_studs[1] / 2 + 1.0, 0.0])
    return SpawnPlacement(pos, False)


def _look_at(eye, target):
    """Roblox CFrame rotation: columns = right, up, back (camera looks down -Z)."""
    fwd = np.asarray(target, float) - np.asarray(eye, float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 1, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return np.stack([right, up, -fwd], axis=1)


# ---- main export -----------------------------------------------------------

def build_place(scene: StyledScene, studs_per_meter: float | None = None,
                place_name: str = "GeneratedScene") -> tuple[ET.ElementTree, dict]:
    theme = scene.theme
    spm = float(studs_per_meter or theme.studs_per_meter)
    pal = theme.palette
    pr = theme.part

    root = ET.Element("roblox", {
        "xmlns:xmime": "http://www.w3.org/2005/05/xmlmime",
        "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
        "xsi:noNamespaceSchemaLocation": "http://www.roblox.com/roblox.xsd",
        "version": "4",
    })
    ET.SubElement(root, "External").text = "null"
    ET.SubElement(root, "External").text = "nil"

    ws, wsp = _item(root, "Workspace")
    _string(wsp, "Name", "Workspace")
    _float(wsp, "Gravity", 196.2)

    model, mp = _item(ws, "Model")
    _string(mp, "Name", place_name)

    lo_all = np.full(3, np.inf)
    hi_all = np.full(3, -np.inf)
    for i, b in enumerate(scene.boxes):
        lo, hi = scene.box_world_min_max(b)
        lo_s, hi_s = lo * spm, hi * spm
        lo_all, hi_all = np.minimum(lo_all, lo_s), np.maximum(hi_all, hi_s)
        entry = pal[b.label]
        _, p = _item(model, "Part")
        _string(p, "Name", f"{entry.name.replace(' ', '')}_{i}")
        _bool(p, "Anchored", True)
        _bool(p, "CanCollide", True)
        _bool(p, "CastShadow", pr.cast_shadow)
        _cframe(p, "CFrame", (lo_s + hi_s) / 2)
        _vector3(p, "size", hi_s - lo_s)
        _color3uint8(p, "Color3uint8", entry.rgb)
        _token(p, "Material", MATERIALS[entry.material])
        _float(p, "Reflectance", pr.reflectance)
        _token(p, "TopSurface", SURFACES[pr.top_surface])
        _token(p, "BottomSurface", SURFACES[pr.bottom_surface])
        for side in ("FrontSurface", "BackSurface", "LeftSurface", "RightSurface"):
            _token(p, side, SURFACES[pr.side_surface])
        _token(p, "shape", 1)  # Enum.PartType.Block

    spawn = find_spawn(scene, spm)
    sp = theme.spawn
    _, s = _item(ws, "SpawnLocation")
    _string(s, "Name", "SpawnLocation")
    _bool(s, "Anchored", True)
    _bool(s, "CanCollide", True)
    _bool(s, "Neutral", True)
    _bool(s, "Enabled", True)
    _prop(s, "int", "Duration", "0")  # no spawn ForceField
    _cframe(s, "CFrame", spawn.position_studs)
    _vector3(s, "size", sp.size_studs)
    _color3uint8(s, "Color3uint8", sp.rgb)
    _token(s, "Material", MATERIALS[sp.material])
    _token(s, "TopSurface", SURFACES["Smooth"])
    _token(s, "BottomSurface", SURFACES["Smooth"])

    # Camera framing the scene from the open (+Z) side, slightly above.
    if np.isfinite(lo_all).all():
        center = (lo_all + hi_all) / 2
        ext = float(np.max(hi_all - lo_all))
        eye = center + np.array([0.0, 0.6 * ext, 1.1 * ext])
        cam, cp = _item(ws, "Camera")
        _string(cp, "Name", "Camera")
        _cframe(cp, "CFrame", eye, _look_at(eye, center))
        _float(cp, "FieldOfView", 70)
        _prop(wsp, "Ref", "CurrentCamera", cam.get("referent"))

    lt = theme.lighting
    _, lp = _item(root, "Lighting")
    _string(lp, "Name", "Lighting")
    _token(lp, "Technology", TECHNOLOGIES[lt.technology])
    _color3(lp, "Ambient", lt.ambient)
    _color3(lp, "OutdoorAmbient", lt.outdoor_ambient)
    _float(lp, "Brightness", lt.brightness)
    _float(lp, "ClockTime", lt.clock_time)
    _float(lp, "GeographicLatitude", lt.geographic_latitude)
    _bool(lp, "GlobalShadows", lt.global_shadows)
    _float(lp, "EnvironmentDiffuseScale", lt.environment_diffuse_scale)
    _float(lp, "EnvironmentSpecularScale", lt.environment_specular_scale)
    _color3(lp, "FogColor", lt.fog_color)
    _float(lp, "FogStart", lt.fog_start)
    _float(lp, "FogEnd", lt.fog_end)
    if lt.atmosphere is not None:
        at = lt.atmosphere
        lighting_item = root.findall("Item")[-1]
        _, ap = _item(lighting_item, "Atmosphere")
        _string(ap, "Name", "Atmosphere")
        _float(ap, "Density", at.density)
        _float(ap, "Offset", at.offset)
        _color3(ap, "Color", at.color)
        _color3(ap, "Decay", at.decay)
        _float(ap, "Glare", at.glare)
        _float(ap, "Haze", at.haze)

    report = {
        **scene.stats, "theme": theme.name, "studs_per_meter": spm,
        "parts": len(scene.boxes),
        "bounds_studs": {"min": lo_all.round(3).tolist(), "max": hi_all.round(3).tolist()},
        "spawn_studs": spawn.position_studs.round(3).tolist(),
        "spawn_on_floor": spawn.on_floor,
    }
    return ET.ElementTree(root), report


def export_rbxlx(scene: StyledScene, out_path: str | Path, studs_per_meter: float | None = None,
                 place_name: str = "GeneratedScene") -> dict:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree, report = build_place(scene, studs_per_meter, place_name)
    ET.indent(tree, space="\t")
    tree.write(out_path, encoding="utf-8", xml_declaration=False)
    report["path"] = str(out_path)
    return report
