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
<style>html,body{{margin:0;height:100%;background:{bg};font-family:system-ui;color:#222}}
model-viewer{{width:100%;height:calc(100% - 40px);--poster-color:transparent}}
header{{height:40px;line-height:40px;padding:0 12px;background:#1d2229;color:#ddd}}
#status{{position:fixed;top:50%;left:0;right:0;text-align:center;font-size:18px;padding:0 24px}}</style>
</head><body><header>{title} &middot; {stats} &middot; drag to look around, scroll to zoom</header>
<div id="status">Loading 3D model&hellip;</div>
<model-viewer src="{glb}" camera-controls {camera} tone-mapping="{tone}" exposure="{exposure}"
  shadow-intensity="{shadow}" interaction-prompt="none"></model-viewer>
<script>
const st = document.getElementById("status"), mv = document.querySelector("model-viewer");
mv.addEventListener("progress", e => {{ st.textContent = "Loading 3D model\u2026 " + Math.round(e.detail.totalProgress * 100) + "%"; }});
mv.addEventListener("load", () => {{ st.remove(); }});
mv.addEventListener("error", () => {{ st.textContent = "Couldn't load the 3D model. Run:  v2w view {title}.html"; }});
setTimeout(() => {{ if (!customElements.get("model-viewer"))
  st.textContent = "The 3D viewer needs an internet connection the first time (it loads the model-viewer script)."; }}, 8000);
</script>
</body></html>"""


def viewer_camera(eye, target, vfov_deg: float = 60.0, limit: tuple | None = None) -> str:
    """model-viewer attributes that put the camera at `eye` looking at `target` (meters)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    d = eye - target
    r = float(np.linalg.norm(d))
    theta = float(np.degrees(np.arctan2(d[0], d[2])))
    phi = float(np.degrees(np.arccos(np.clip(d[1] / max(r, 1e-6), -1, 1))))
    t = " ".join(f"{v:.2f}m" for v in target)
    if limit is None:
        lo, hi = "auto auto 0.5m", f"auto auto {4 * r:.0f}m"
    else:   # (yaw deg, pitch deg, closest radius m): stay near where the video was filmed
        yaw, pitch, rmin = limit
        lo = f"{theta - yaw:.1f}deg {phi - pitch:.1f}deg {rmin:.2f}m"
        hi = f"{theta + yaw:.1f}deg {phi + pitch:.1f}deg {r * 1.3:.2f}m"
    return (f'camera-target="{t}" camera-orbit="{theta:.1f}deg {phi:.1f}deg {r:.2f}m" '
            f'field-of-view="{vfov_deg:.1f}deg" max-field-of-view="{max(vfov_deg, 45):.1f}deg" '
            f'min-camera-orbit="{lo}" max-camera-orbit="{hi}"')


def write_preview_html(glb_path: str | Path, stats: str = "", eye=None, target=None,
                       embed: bool = True, embed_max_mb: float = 40.0, vfov_deg: float = 60.0,
                       photo: bool = False, background: str = "#cfdce6",
                       orbit_limit: tuple | None = None) -> Path:
    """<model-viewer> page next to the .glb (open with `v2w view`). With `eye`/`target` it
    opens where the video was filmed from; otherwise it slowly orbits the whole scene."""
    glb_path = Path(glb_path)
    html = glb_path.with_suffix(".html")
    camera = (viewer_camera(eye, target, vfov_deg, orbit_limit) if eye is not None and target is not None
              else "auto-rotate")
    # Embed the model so the page also works when double-clicked (file:// pages can't fetch
    # neighbouring files in Safari/Chrome). Very large scenes keep a relative link instead.
    src = glb_path.name
    if embed and glb_path.stat().st_size <= embed_max_mb * 2**20:
        import base64
        src = "data:model/gltf-binary;base64," + base64.b64encode(glb_path.read_bytes()).decode("ascii")
    look = ({"tone": "none", "exposure": "1", "shadow": "0"} if photo else
            {"tone": "neutral", "exposure": "0.85", "shadow": "0.6"})
    html.write_text(PREVIEW_HTML.format(title=glb_path.stem, stats=stats, glb=src, camera=camera,
                                        bg=background, **look))
    return html


def _glb_make_unlit(data: bytes) -> bytes:
    """Mark every material KHR_materials_unlit: photo textures already contain the lighting."""
    import json
    import struct

    magic, version, _ = struct.unpack_from("<III", data, 0)
    jlen, jtype = struct.unpack_from("<II", data, 12)
    doc = json.loads(data[20:20 + jlen])
    rest = data[20 + jlen:]
    for m in doc.get("materials", []):
        m.setdefault("extensions", {})["KHR_materials_unlit"] = {}
        m["doubleSided"] = True
    used = doc.setdefault("extensionsUsed", [])
    if "KHR_materials_unlit" not in used:
        used.append("KHR_materials_unlit")
    j = json.dumps(doc, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    body = struct.pack("<II", len(j), jtype) + j + rest
    return struct.pack("<III", magic, version, 12 + len(body)) + body


def export_photo_glb(scene, out_path: str | Path, jpeg_quality: int = 90) -> Path:
    """PhotoScene -> .glb: one textured mesh per keyframe patch, JPEG textures, unlit."""
    import io

    import trimesh
    from PIL import Image

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tscene = trimesh.Scene()
    for k, p in enumerate(scene.patches):
        buf = io.BytesIO()
        Image.fromarray(p.image).save(buf, "JPEG", quality=jpeg_quality)
        buf.seek(0)
        tex = Image.open(buf)                         # keeps format=JPEG inside the .glb
        mat = trimesh.visual.material.PBRMaterial(
            baseColorTexture=tex, metallicFactor=0.0, roughnessFactor=1.0, doubleSided=True)
        mesh = trimesh.Trimesh(vertices=p.vertices, faces=p.faces, process=False,
                               visual=trimesh.visual.TextureVisuals(uv=p.uvs, material=mat))
        name = f"patch{k:03d}_frame{p.frame:05d}"        # unique: one frame can give 2 patches
        tscene.add_geometry(mesh, node_name=name, geom_name=name)
    out_path.write_bytes(_glb_make_unlit(tscene.export(file_type="glb")))
    return out_path
