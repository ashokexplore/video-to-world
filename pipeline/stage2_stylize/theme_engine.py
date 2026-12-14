"""JSON theme profiles: palette quantization, materials, part surfaces, lighting.

A theme is pure data (``configs/themes/<name>.json``) validated by pydantic, so new
theme packs (Phase 2) are config drops, not code changes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator

THEMES_DIR = Path(__file__).resolve().parents[2] / "configs" / "themes"

# Material names/ids for the optional .rbxlx exporter (its public Enum.Material list).
MATERIALS: dict[str, int] = {
    "Plastic": 256, "SmoothPlastic": 272, "Neon": 288, "Wood": 512, "WoodPlanks": 528,
    "Marble": 784, "Basalt": 788, "Slate": 800, "CrackedLava": 804, "Concrete": 816,
    "Limestone": 820, "Granite": 832, "Pavement": 836, "Brick": 848, "Pebble": 864,
    "Cobblestone": 880, "Rock": 896, "Sandstone": 912, "CorrodedMetal": 1040,
    "DiamondPlate": 1056, "Foil": 1072, "Metal": 1088, "Grass": 1280, "LeafyGrass": 1284,
    "Sand": 1296, "Fabric": 1312, "Snow": 1328, "Mud": 1344, "Ground": 1360,
    "Asphalt": 1376, "Salt": 1392, "Ice": 1536, "Glacier": 1552, "Glass": 1568,
    "ForceField": 1584, "Cardboard": 2304, "Carpet": 2305, "CeramicTiles": 2306,
    "ClayRoofTiles": 2307, "RoofShingles": 2308, "Leather": 2309, "Plaster": 2310,
    "Rubber": 2311,
}
# Enum.SurfaceType
SURFACES: dict[str, int] = {"Smooth": 0, "Glue": 1, "Weld": 2, "Studs": 3, "Inlet": 4,
                            "Universal": 5, "SmoothNoOutlines": 10}
# Enum.Technology
TECHNOLOGIES: dict[str, int] = {"Voxel": 1, "Compatibility": 2, "ShadowMap": 3, "Future": 4}

RGB = tuple[int, int, int]


class PaletteEntry(BaseModel):
    name: str
    rgb: RGB
    material: str = "Plastic"

    @field_validator("material")
    @classmethod
    def _known_material(cls, v: str) -> str:
        if v not in MATERIALS:
            raise ValueError(f"unknown material {v!r}")
        return v


class ColorRules(BaseModel):
    space: Literal["lab", "rgb"] = "lab"
    saturation: float = 1.0      # multiplier applied before palette matching
    brightness: float = 1.0      # multiplier applied before palette matching
    smoothing_passes: int = 1    # 3x3x3 majority filter passes over voxel labels


class PartRules(BaseModel):
    top_surface: str = "Smooth"
    bottom_surface: str = "Smooth"
    side_surface: str = "Smooth"
    reflectance: float = 0.0
    cast_shadow: bool = True

    @field_validator("top_surface", "bottom_surface", "side_surface")
    @classmethod
    def _known_surface(cls, v: str) -> str:
        if v not in SURFACES:
            raise ValueError(f"unknown SurfaceType {v!r}")
        return v


class AtmosphereRules(BaseModel):
    density: float = 0.3
    offset: float = 0.25
    color: RGB = (199, 199, 199)
    decay: RGB = (106, 112, 125)
    glare: float = 0.0
    haze: float = 0.0


class LightingRules(BaseModel):
    technology: str = "ShadowMap"
    ambient: RGB = (70, 70, 70)
    outdoor_ambient: RGB = (128, 128, 128)
    brightness: float = 2.0
    clock_time: float = 14.0
    geographic_latitude: float = 41.73
    global_shadows: bool = True
    environment_diffuse_scale: float = 0.0
    environment_specular_scale: float = 0.0
    fog_color: RGB = (192, 192, 192)
    fog_start: float = 0.0
    fog_end: float = 100000.0
    atmosphere: AtmosphereRules | None = None

    @field_validator("technology")
    @classmethod
    def _known_tech(cls, v: str) -> str:
        if v not in TECHNOLOGIES:
            raise ValueError(f"unknown Lighting.Technology {v!r}")
        return v


class SpawnRules(BaseModel):
    rgb: RGB = (163, 162, 165)
    material: str = "Plastic"
    size_studs: tuple[float, float, float] = (6.0, 1.0, 6.0)
    clearance_studs: float = 7.0  # free headroom required above the spawn pad (R15 ~5.5)


class Theme(BaseModel):
    name: str
    display_name: str = ""
    status: Literal["stable", "stub", "experimental"] = "stable"
    description: str = ""
    voxel_size_m: float = Field(0.25, gt=0)
    studs_per_meter: float = Field(4.0, gt=0)
    color: ColorRules = ColorRules()
    palette: list[PaletteEntry] = Field(min_length=1)
    part: PartRules = PartRules()
    lighting: LightingRules = LightingRules()
    spawn: SpawnRules = SpawnRules()

    # ---- color quantization -------------------------------------------------

    def palette_rgb(self) -> np.ndarray:
        return np.array([p.rgb for p in self.palette], dtype=np.uint8)

    def quantize(self, colors: np.ndarray) -> np.ndarray:
        """Map (N,3) uint8 colors to palette indices (N,) int."""
        c = adjust_colors(np.asarray(colors, np.uint8), self.color.saturation, self.color.brightness)
        pal = self.palette_rgb()
        if self.color.space == "lab":
            a, b = srgb_to_lab(c), srgb_to_lab(pal)
        else:
            a, b = c.astype(np.float32), pal.astype(np.float32)
        d = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
        return d.argmin(axis=1)


def load_theme(name_or_path: str | Path) -> Theme:
    p = Path(name_or_path)
    if not p.suffix:
        p = THEMES_DIR / f"{name_or_path}.json"
    if not p.exists():
        raise FileNotFoundError(f"theme not found: {name_or_path} (looked in {THEMES_DIR})")
    return Theme.model_validate(json.loads(p.read_text()))


def list_themes() -> list[Theme]:
    return [load_theme(p) for p in sorted(THEMES_DIR.glob("*.json"))]


# ---- color helpers ----------------------------------------------------------

def adjust_colors(rgb: np.ndarray, saturation: float = 1.0, brightness: float = 1.0) -> np.ndarray:
    if saturation == 1.0 and brightness == 1.0:
        return rgb
    f = rgb.astype(np.float32)
    gray = f @ np.array([0.299, 0.587, 0.114], np.float32)
    f = gray[:, None] + (f - gray[:, None]) * saturation
    f *= brightness
    return np.clip(np.round(f), 0, 255).astype(np.uint8)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB uint8 (N,3) -> CIE L*a*b* (D65), float32."""
    c = np.asarray(rgb, np.float32) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]], np.float32)
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883], np.float32)
    e = 216 / 24389
    k = 24389 / 27
    f = np.where(xyz > e, np.cbrt(xyz), (k * xyz + 16) / 116)
    L = 116 * f[:, 1] - 16
    a = 500 * (f[:, 0] - f[:, 1])
    b = 200 * (f[:, 1] - f[:, 2])
    return np.stack([L, a, b], axis=1)
