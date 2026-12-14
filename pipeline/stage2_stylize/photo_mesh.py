"""Photo mode: the video's own pixels as textures on per-keyframe depth surfaces.

Every keyframe becomes a grid mesh: each grid vertex is lifted to 3D with that frame's depth
and pose, and the frame itself is the texture. Where several frames see the same surface,
only the frame closest to it keeps it (sharpest pixels), so the patches tile instead of
stacking. Seen from the filming path the result looks like the video; walking far from the
path shows stretching and holes, because nothing behind the visible surfaces was filmed.

Sky pixels (no depth) are placed on a distant shell, so the opening view keeps the sky too.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PhotoPatch:
    vertices: np.ndarray      # (V,3) world meters, Y-up
    uvs: np.ndarray           # (V,2) OpenGL convention (v up), as trimesh expects
    faces: np.ndarray         # (F,3) int
    image: np.ndarray         # (h,w,3) uint8 RGB texture
    frame: int                # source video frame index
    sky: np.ndarray | None = None   # (V,) True for vertices on the distant sky shell


@dataclass
class PhotoScene:
    patches: list[PhotoPatch]
    eye: np.ndarray           # first camera position (world m)
    forward: np.ndarray       # first camera viewing direction (world, unit)
    vfov_deg: float
    sky_rgb: tuple[int, int, int]
    stats: dict = field(default_factory=dict)


def _grid(w: int, h: int, step: int) -> tuple[np.ndarray, np.ndarray]:
    us = np.unique(np.r_[np.arange(0, w, step), w - 1])
    vs = np.unique(np.r_[np.arange(0, h, step), h - 1])
    return np.meshgrid(us, vs)


def _grid_faces(gh: int, gw: int) -> np.ndarray:
    i = np.arange(gh - 1)[:, None] * gw + np.arange(gw - 1)[None, :]
    a, b, c, d = i, i + 1, i + gw, i + gw + 1
    return np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3),
                           np.stack([b, c, d], -1).reshape(-1, 3)])


def build_photo_scene(views: dict, T: np.ndarray, scale: float = 1.0, step: int = 4,
                      max_frames: int = 40, sky_distance: float | None = None,
                      grazing_cos: float = 0.03, sheet_cos: float = 0.15,
                      max_depth_ratio: float = 1.4,
                      consistency: float = 0.15, backdrop_push: float = 1.04,
                      carve_margin: float = 0.25, carve_votes: int = 2) -> PhotoScene:
    """``views``: the reconstruction's .views.npz (images, depths, sky, poses, K, frames).
    ``T``/``scale``: source -> world transform from ``level_and_scale``.

    Floaters are carved: a vertex that ``carve_votes`` other frames look straight through
    (they see a surface more than ``carve_margin`` farther behind it) is dropped. This removes
    the ghost copies thin objects (palm trunks, poles) get from per-frame depth disagreement.

    The first frame is also added whole as a backdrop, pushed ``backdrop_push`` x farther
    from its camera: seams between patches then show the right pixels instead of background.
    """
    images, depths = views["images"], views["depths"].astype(np.float32)
    sky, poses = views["sky"].astype(bool), views["poses"].astype(np.float64)
    fx, fy, cx, cy = (float(v) for v in views["K"])
    frames = np.asarray(views["frames"])
    sel = np.unique(np.linspace(0, len(images) - 1, min(max_frames, len(images))).round().astype(int))
    images, depths, sky, poses, frames = images[sel], depths[sel], sky[sel], poses[sel], frames[sel]
    n, h, w = depths.shape
    centers = poses[:, :3, 3]
    w2c = np.linalg.inv(poses)

    U, V = _grid(w, h, step)
    gh, gw = U.shape
    faces_all = _grid_faces(gh, gw)
    rays = np.stack([(U - cx) / fx, (V - cy) / fy, np.ones_like(U, float)], -1).reshape(-1, 3)

    valid_d = depths[depths > 0]
    if sky_distance is None:   # source units; well past the farthest real surface
        sky_distance = 1.5 * float(np.percentile(valid_d, 99)) if len(valid_d) else 100.0

    # Pass 1: lift every frame's grid to the source world frame.
    lifted = []
    for i in range(n):
        d = depths[i][V, U].reshape(-1)
        s = sky[i][V, U].reshape(-1) & (d <= 0)
        dd = np.where(s, sky_distance, d)
        X = rays * dd[:, None]
        P = X @ poses[i, :3, :3].T + poses[i, :3, 3]
        lifted.append((P, d > 0, s))

    # Pass 2: keep a vertex only in the frame closest to it (among frames that see it).
    def projects(j, P):
        Xc = P @ w2c[j, :3, :3].T + w2c[j, :3, 3]
        z = Xc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = fx * Xc[:, 0] / z + cx
            v = fy * Xc[:, 1] / z + cy
        inside = (z > 1e-3) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
        return Xc, z, u, v, inside

    up_src = T[:3, :3].T @ np.array([0.0, 1.0, 0.0])      # world up, in source coordinates

    def surface_ok(i, P, s, d, sheets: bool = True):
        """Triangles that aren't rubber sheets across depth edges or sky/ground bridges."""
        Fv = faces_all
        tri_sky = s[Fv]
        ok = tri_sky.all(1) | (~tri_sky).all(1)
        a, b, c = P[Fv[:, 0]], P[Fv[:, 1]], P[Fv[:, 2]]
        nrm = np.cross(b - a, c - a)
        nl = np.linalg.norm(nrm, axis=1) + 1e-12
        ray = (a + b + c) / 3 - centers[i]
        cosang = np.abs((nrm * ray).sum(1)) / (nl * (np.linalg.norm(ray, axis=1) + 1e-12))
        dt = d[Fv]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = dt.max(1) / np.maximum(dt.min(1), 1e-6)
        # Rubber sheets bridge a foreground edge and the background: seen edge-on AND upright.
        # Ground seen at a shallow angle is edge-on too, but its normal points up: keep it.
        upright = np.abs(nrm @ up_src) / nl < 0.8
        solid_ok = (cosang > grazing_cos) & (ratio < max_depth_ratio)
        if sheets:
            solid_ok &= ~(upright & (cosang < sheet_cos))
        return ok & (tri_sky.all(1) | solid_ok)

    def make_patch(i, P, keep_v, tri_ok, push=1.0):
        F = faces_all[keep_v[faces_all].all(1) & tri_ok]
        if len(F) == 0:
            return None
        used = np.unique(F)
        remap = -np.ones(len(P), np.int64)
        remap[used] = np.arange(len(used))
        Pu = centers[i] + (P[used] - centers[i]) * push
        Pw = scale * (Pu @ T[:3, :3].T + T[:3, 3])
        uv = np.stack([U.reshape(-1)[used] / (w - 1), 1.0 - V.reshape(-1)[used] / (h - 1)], -1)
        return PhotoPatch(Pw.astype(np.float32), uv.astype(np.float32),
                          remap[F].astype(np.uint32), images[i], int(frames[i]), sky=s[used])

    patches, kept_tris = [], 0
    P0, solid0, s0 = lifted[0]
    d0 = np.where(s0, sky_distance, depths[0][V, U].reshape(-1))
    # Backdrop: keep thin things (palm fronds) whole; its sheets sit behind the other patches.
    back = make_patch(0, P0, solid0 | s0, surface_ok(0, P0, s0, d0, sheets=False), push=backdrop_push)
    if back is not None:
        patches.append(back)
    for i in range(n):
        P, solid, s = lifted[i]
        keep = solid | s
        r_i = np.linalg.norm(P - centers[i], axis=1)
        votes = np.zeros(len(P), np.int32)
        for j in range(n):
            if j == i:
                continue
            _, z, u, v, inside = projects(j, P)
            ui = np.clip(np.nan_to_num(u).round().astype(int), 0, w - 1)
            vi = np.clip(np.nan_to_num(v).round().astype(int), 0, h - 1)
            # Solid: j claims it if j sees the same surface (consistent depth) from closer.
            dj = depths[j][vi, ui]
            seen = inside & (dj > 0) & (np.abs(z - dj) < consistency * z)
            r_j = np.linalg.norm(P - centers[j], axis=1)
            claim = solid & seen & (r_j < r_i)
            votes += solid & inside & (dj > 0) & (z < (1 - carve_margin) * dj)
            # Sky: the earliest frame whose view contains that direction keeps it.
            if j < i:
                claim |= s & inside & sky[j][vi, ui]
            keep &= ~claim
        keep &= ~(solid & (votes >= carve_votes))
        if i == 0:
            keep &= ~s          # frame 0's sky is already in the backdrop
        d = np.where(s, sky_distance, depths[i][V, U].reshape(-1))
        patch = make_patch(i, P, keep, surface_ok(i, P, s, d))
        if patch is None:
            continue
        patches.append(patch)
        kept_tris += len(patch.faces)

    R = T[:3, :3]
    eye = scale * (R @ centers[0] + T[:3, 3])
    fwd = R @ poses[0, :3, :3] @ np.array([0.0, 0.0, 1.0])
    sky_px = images[sky] if sky.any() else np.array([[190, 210, 230]])
    sky_rgb = tuple(int(c) for c in np.median(sky_px.reshape(-1, 3), axis=0))
    vfov = float(np.degrees(2 * np.arctan(h / 2 / fy)))
    c = depths[0][h // 3: 2 * h // 3, w // 3: 2 * w // 3]
    focus = scale * float(np.median(c[c > 0])) if (c > 0).any() else 10.0
    walked = scale * float(np.linalg.norm(centers[-1] - centers[0]))
    kept_tris += len(back.faces) if back is not None else 0
    return PhotoScene(patches, eye, fwd / np.linalg.norm(fwd), vfov, sky_rgb,
                      stats={"frames": int(n), "patches": len(patches), "triangles": int(kept_tris),
                             "grid_step_px": step, "focus_m": round(focus, 2),
                             "path_length_m": round(walked, 2)})


def surface_points(scene: PhotoScene) -> tuple[np.ndarray, np.ndarray]:
    """Colored points (world m, RGB uint8) from a PhotoScene's solid surfaces, sky excluded.

    Feeding these to the voxelizer gives toy blocks that follow the cleaned per-frame
    surfaces (best frame per spot, ghosts carved) instead of the noisier fused scan.
    """
    pts, cols = [], []
    for p in scene.patches:
        solid = ~p.sky if p.sky is not None else np.ones(len(p.vertices), bool)
        if not solid.any():
            continue
        h, w = p.image.shape[:2]
        u = np.clip((p.uvs[solid, 0] * (w - 1)).round().astype(int), 0, w - 1)
        v = np.clip(((1 - p.uvs[solid, 1]) * (h - 1)).round().astype(int), 0, h - 1)
        pts.append(p.vertices[solid])
        cols.append(p.image[v, u])
    if not pts:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
    return np.concatenate(pts).astype(np.float32), np.concatenate(cols).astype(np.uint8)
