"""Export a StyledScene as a flat-shaded .glb (meters, Y-up: glTF's native frame)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pipeline.stage2_stylize.scene_model import StyledScene

# Per box: 6 faces x 4 verts (unshared, for flat shading), 2 tris per face.
_CORNERS = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], np.float64)
_FACES = [  # corner indices, CCW seen from outside
    (0, 1, 3, 2),  # -X
    (4, 6, 7, 5),  # +X
    (0, 4, 5, 1),  # -Y
    (2, 3, 7, 6),  # +Y
    (0, 2, 6, 4),  # -Z
    (1, 5, 7, 3),  # +Z
]
_QUAD_IDX = np.array([c for f in _FACES for c in f])
_SHADE = np.repeat([0.78, 0.78, 0.6, 1.0, 0.88, 0.88], 4)  # baked flat lighting per face


def scene_to_trimesh(scene: StyledScene, bake_shading: bool = True):
    import trimesh

    n = len(scene.boxes)
    if n == 0:
        return trimesh.Trimesh()
    lo = np.empty((n, 3))
    hi = np.empty((n, 3))
    rgb = np.empty((n, 3))
    for i, b in enumerate(scene.boxes):
        lo[i], hi[i] = scene.box_world_min_max(b)
        rgb[i] = scene.theme.palette[b.label].rgb
    corners = lo[:, None, :] + _CORNERS[None] * (hi - lo)[:, None, :]       # (n,8,3)
    verts = corners[:, _QUAD_IDX, :].reshape(-1, 3)                          # (n*24,3)
    base = (np.arange(n) * 24)[:, None, None]
    q = np.arange(6)[None, :, None] * 4
    tri = np.array([[0, 1, 2], [0, 2, 3]])[None, None]                       # (1,1,2,3)
    faces = (base[..., None] + q[..., None] + tri).reshape(-1, 3)
    shade = _SHADE if bake_shading else np.ones(24)
    vcol = np.clip(rgb[:, None, :] * shade[None, :, None], 0, 255).reshape(-1, 3)
    vcol = np.concatenate([vcol, np.full((len(vcol), 1), 255)], axis=1).astype(np.uint8)
    return trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=vcol, process=False)


def export_glb(scene: StyledScene, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh = scene_to_trimesh(scene)
    mesh.export(out_path, file_type="glb")
    return out_path


PREVIEW_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>{title}</title>
<script type="module" src="https://ajax.googleapis.com/ajax/libs/model-viewer/4.0.0/model-viewer.min.js"></script>
<style>html,body{{margin:0;height:100%;background:#cfdce6;font-family:system-ui;color:#222}}
model-viewer{{width:100%;height:calc(100% - 40px);--poster-color:transparent}}
header{{height:40px;line-height:40px;padding:0 12px;background:#1d2229;color:#ddd}}</style>
</head><body><header>{title} &middot; {stats} &middot; drag to look around, scroll to zoom</header>
<model-viewer src="{glb}" camera-controls {camera} tone-mapping="neutral" exposure="0.85"
  shadow-intensity="0.6" interaction-prompt="none"></model-viewer>
</body></html>"""


def viewer_camera(eye, target) -> str:
    """model-viewer attributes that put the camera at `eye` looking at `target` (meters)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    d = eye - target
    r = float(np.linalg.norm(d))
    theta = float(np.degrees(np.arctan2(d[0], d[2])))
    phi = float(np.degrees(np.arccos(np.clip(d[1] / max(r, 1e-6), -1, 1))))
    t = " ".join(f"{v:.2f}m" for v in target)
    return (f'camera-target="{t}" camera-orbit="{theta:.1f}deg {phi:.1f}deg {r:.2f}m" '
            f'field-of-view="60deg" min-camera-orbit="auto auto 0.5m" max-camera-orbit="auto auto {4 * r:.0f}m"')


def write_preview_html(glb_path: str | Path, stats: str = "", eye=None, target=None) -> Path:
    """<model-viewer> page next to the .glb (open with `v2w view`). With `eye`/`target` it
    opens where the video was filmed from; otherwise it slowly orbits the whole scene."""
    glb_path = Path(glb_path)
    html = glb_path.with_suffix(".html")
    camera = viewer_camera(eye, target) if eye is not None and target is not None else "auto-rotate"
    html.write_text(PREVIEW_HTML.format(title=glb_path.stem, stats=stats, glb=glb_path.name,
                                        camera=camera))
    return html
