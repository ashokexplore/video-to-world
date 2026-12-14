"""Stage 1 reconstruction: keyframes -> fused colored point cloud (cached as .ply).

Two pluggable seams:

* ``DepthModel``            - per-frame metric depth (default: Depth Anything V2
                              Metric-Indoor Small via HF transformers, CPU).
* ``ReconstructionBackend`` - frames -> PointCloud. ``mono_depth_fusion`` (default)
                              chains depth + ORB/PnP visual odometry + TSDF fusion.
                              ``dust3r`` / ``mast3r`` are registered stubs for the
                              multi-view transformer route.

A Phase 2 GPU worker (Modal/RunPod) only needs to implement
``ReconstructionBackend.reconstruct`` and return a PointCloud; Stage 2 is unchanged.

Output frame: OpenCV camera frame of the first keyframe (X right, Y down, Z fwd),
flagged ``opencv_camera`` so Stage 2 rotates to Y-up and levels the floor.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

import cv2
import numpy as np

from pipeline.common.pointcloud import PointCloud

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------

@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float) -> "Intrinsics":
        f = 0.5 * width / np.tan(np.deg2rad(hfov_deg) / 2)
        return cls(f, f, width / 2.0, height / 2.0, width, height)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], np.float64)


def backproject(depth: np.ndarray, K: Intrinsics, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Depth (H,W) meters -> (N,3) camera-frame points and (N,2) pixel coords (valid only)."""
    h, w = depth.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[::stride, ::stride]
    m = np.isfinite(z) & (z > 0)
    u, v, z = u[m].astype(np.float64), v[m].astype(np.float64), z[m].astype(np.float64)
    x = (u - K.cx) * z / K.fx
    y = (v - K.cy) * z / K.fy
    return np.stack([x, y, z], 1), np.stack([u, v], 1)


def flying_pixel_mask(depth: np.ndarray, rel_thresh: float = 0.08) -> np.ndarray:
    """True where depth is locally smooth. Kills depth-edge 'streaks' (threshold is a guess)."""
    gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return np.hypot(gx, gy) < rel_thresh * np.maximum(depth, 1e-3)


# ---------------------------------------------------------------------------
# Depth models
# ---------------------------------------------------------------------------

class DepthModel(Protocol):
    name: str

    def predict(self, rgb: np.ndarray, frame_index: int | None = None) -> np.ndarray:
        """RGB uint8 (H,W,3) -> metric depth (H,W) float32 meters (0/NaN = invalid)."""


class DepthAnythingV2:
    """Depth Anything V2 via ``transformers`` on CPU.

    Default checkpoint is the *metric indoor* Small variant (~25M params, ~100 MB),
    which predicts meters directly. Relative checkpoints predict inverse depth; we
    convert with ``relative_scale / disparity`` - a rough guess, prefer metric.
    """

    DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

    def __init__(self, model_id: str = DEFAULT_MODEL, metric: bool | None = None,
                 relative_scale: float = 2.0, num_threads: int | None = None):
        self.model_id = model_id
        self.metric = ("Metric" in model_id) if metric is None else metric
        self.relative_scale = relative_scale
        self.num_threads = num_threads
        self.name = f"depth_anything_v2:{model_id}"
        # A metric model judges distance from apparent size, so on a lens wider than its
        # training camera it over-estimates depth by f_ref / f_true; the backend corrects
        # with this value. Indoor = Hypersim (60 deg hFOV); Outdoor = Virtual KITTI 2
        # (1242 px wide, fx ~725 -> ~81 deg).
        if not self.metric:
            self.reference_hfov_deg = None
        elif "Outdoor" in model_id:
            self.reference_hfov_deg = 81.0
        else:
            self.reference_hfov_deg = 60.0
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        except ImportError as e:  # pragma: no cover - optional deps
            raise ImportError("Real reconstruction needs the 'recon' extra: "
                              "pip install -e '.[recon]'") from e
        if self.num_threads:
            torch.set_num_threads(self.num_threads)
        log.info("loading %s (CPU)...", self.model_id)
        self._processor = AutoImageProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForDepthEstimation.from_pretrained(self.model_id).eval()

    def predict(self, rgb: np.ndarray, frame_index: int | None = None) -> np.ndarray:
        import torch
        from PIL import Image

        self._load()
        h, w = rgb.shape[:2]
        inputs = self._processor(images=Image.fromarray(rgb), return_tensors="pt")
        with torch.inference_mode():
            pred = self._model(**inputs).predicted_depth  # (1, h', w')
        pred = torch.nn.functional.interpolate(pred[:, None], size=(h, w), mode="bicubic",
                                               align_corners=False)[0, 0].numpy().astype(np.float32)
        if self.metric:
            return np.clip(pred, 0, None)
        disp = np.clip(pred, 1e-6, None)
        disp = disp / np.percentile(disp, 95)
        return (self.relative_scale / disp).astype(np.float32)


class CallableDepth:
    """Adapter: wrap any ``f(rgb, frame_index) -> depth`` (tests, oracle depth, remote GPU)."""

    def __init__(self, fn: Callable[[np.ndarray, int | None], np.ndarray], name: str = "callable"):
        self.fn, self.name = fn, name

    def predict(self, rgb, frame_index=None):
        return np.asarray(self.fn(rgb, frame_index), np.float32)


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

@dataclass
class ReconConfig:
    hfov_deg: float = 65.0        # GUESS: typical phone main camera; override per device
    max_depth_m: float = 8.0
    min_depth_m: float = 0.1
    fusion: str = "auto"          # "tsdf" | "points" | "auto" (tsdf if open3d importable)
    tsdf_voxel_m: float = 0.02
    tsdf_trunc_m: float = 0.08
    tsdf_min_weight: float = 0.5  # 0.5 keeps single-view surfaces; raise to denoise
    tsdf_block_count: int = 100_000
    points_stride: int = 2
    orb_features: int = 3000
    orb_fast_threshold: int = 7   # fallback when the default (20) finds < orb_min_kps corners
    orb_min_kps: int = 500        # e.g. painted walls; low threshold hurts textured scenes
    min_pnp_inliers: int = 40
    track_lookback: int = 3
    mask_sky: bool = False            # drop bright, flat regions touching the top edge (outdoor)
    mask_occluders: bool = False      # drop top-to-bottom dark bands (window frames filmed through)
    border_margin: float = 0.0        # ignore this fraction of width at left/right image edges
    chain_depth_scale: bool = True    # rescale each new depth map to agree with the previous frame
    fov_depth_correction: bool = True  # rescale metric depth for lenses wider/narrower than training
    views_path: str | None = None      # also save per-frame image/depth/sky/pose (.npz) for photo mode
    extra: dict = field(default_factory=dict)


Frame = tuple[int, np.ndarray]  # (source frame index, RGB uint8)


class ReconstructionBackend(ABC):
    name: str = "base"

    @abstractmethod
    def reconstruct(self, frames: Sequence[Frame], cfg: ReconConfig) -> PointCloud: ...


class MonoDepthFusionBackend(ReconstructionBackend):
    """Per-frame metric depth + feature-based VO + TSDF (or point) fusion. CPU-only.

    Poses: ORB matches between consecutive keyframes; previous frame's depth lifts
    its keypoints to 3D (world), ``solvePnPRansac`` gives the new camera pose.
    The new frame's depth is rescaled to agree with the map (median ratio), which
    damps per-frame monocular scale jitter.
    """

    name = "mono_depth_fusion"

    def __init__(self, depth_model: DepthModel | None = None):
        self.depth_model = depth_model or DepthAnythingV2()

    def reconstruct(self, frames: Sequence[Frame], cfg: ReconConfig) -> PointCloud:
        if not frames:
            raise ValueError("no frames")
        h, w = frames[0][1].shape[:2]
        K = Intrinsics.from_fov(w, h, cfg.hfov_deg)
        ref = getattr(self.depth_model, "reference_hfov_deg", None)
        fov_scale = (np.tan(np.deg2rad(ref) / 2) / np.tan(np.deg2rad(cfg.hfov_deg) / 2)
                     if ref and cfg.fov_depth_correction else 1.0)
        if fov_scale != 1.0:
            log.info("depth x%.3f: model reference hFOV %.0f deg vs camera %.0f deg",
                     fov_scale, ref, cfg.hfov_deg)
        orb = cv2.ORB_create(cfg.orb_features)
        orb_sensitive = cv2.ORB_create(cfg.orb_features, fastThreshold=cfg.orb_fast_threshold)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        # Tracking runs in segments: when a frame can't be posed against any of the
        # last `track_lookback` posed frames (e.g. a blank wall), the current segment
        # ends and a new one starts at that frame. The longest segment is fused, so
        # one untrackable stretch no longer throws away the whole video.
        segments: list[dict] = []
        seg = None
        for n, (fidx, rgb) in enumerate(frames):
            d = self.depth_model.predict(rgb, fidx).astype(np.float32) * np.float32(fov_scale)
            d[(d < cfg.min_depth_m) | (d > cfg.max_depth_m) | ~np.isfinite(d)] = 0
            d[~flying_pixel_mask(d)] = 0
            sky = sky_mask(rgb) if cfg.mask_sky else np.zeros(d.shape, bool)
            d[sky] = 0
            if cfg.mask_occluders:
                d[frame_occluder_mask(rgb)] = 0
            if cfg.border_margin > 0:
                # Monocular depth collapses at image borders next to out-of-view occluders
                # (measured: 7 m vs 28 m true); overlapping neighbours cover this strip.
                bm = int(round(cfg.border_margin * d.shape[1]))
                d[:, :bm] = 0
                d[:, d.shape[1] - bm:] = 0
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            kps, desc = orb.detectAndCompute(gray, None)
            if len(kps) < cfg.orb_min_kps:
                kps, desc = orb_sensitive.detectAndCompute(gray, None)
            pose = None
            if seg is not None:
                for ref in reversed(seg["refs"][-max(1, cfg.track_lookback):]):
                    res = self._estimate_pose(ref, kps, desc, d, K, matcher, cfg)
                    if res is not None:
                        pose, scale = res
                        if cfg.chain_depth_scale:
                            d = d * scale
                        break
                if pose is None:
                    log.warning("frame %d: tracking lost, starting a new segment", fidx)
            if pose is None:
                seg = {"depths": [], "poses": [], "kept": [], "refs": [], "sky": []}
                segments.append(seg)
                pose = np.eye(4)
            seg["depths"].append(d)
            seg["sky"].append(sky)
            seg["poses"].append(pose)
            seg["kept"].append(fidx)
            seg["refs"].append((kps, desc, d, pose))
            log.info("frame %d/%d (src %d): %d kps, segment %d",
                     n + 1, len(frames), fidx, len(kps), len(segments))

        best = max(segments, key=lambda s: len(s["kept"]))
        depths, poses, kept = best["depths"], best["poses"], best["kept"]
        if len(segments) > 1:
            log.warning("tracking split into %d segments %s; fusing the longest (%d frames)",
                        len(segments), [len(s["kept"]) for s in segments], len(kept))

        if cfg.views_path:
            rgb_by_idx = dict(frames)
            np.savez_compressed(
                cfg.views_path, images=np.stack([rgb_by_idx[fi] for fi in kept]),
                depths=np.stack(depths).astype(np.float16), sky=np.stack(best["sky"]),
                poses=np.stack(poses), frames=np.asarray(kept),
                K=np.array([K.fx, K.fy, K.cx, K.cy]))
        use_tsdf = cfg.fusion == "tsdf" or (cfg.fusion == "auto" and _has_open3d())
        rgbs = {fi: im for fi, im in frames}
        imgs = [rgbs[fi] for fi in kept]
        if use_tsdf:
            pts, cols = _fuse_tsdf(imgs, depths, poses, K, cfg)
        else:
            pts, cols = _fuse_points(imgs, depths, poses, K, cfg)
        return PointCloud(pts, cols, frame="opencv_camera", meta={
            "backend": self.name, "depth_model": self.depth_model.name,
            "frames_used": kept, "frames_total": len(frames),
            "segments": [s["kept"] for s in segments],
            "fusion": "tsdf" if use_tsdf else "points", "hfov_deg": cfg.hfov_deg,
            "poses_cam_to_world": [p.round(5).tolist() for p in poses],
        })

    @staticmethod
    def _estimate_pose(prev, kps, desc, depth, K, matcher, cfg):
        pkps, pdesc, pdepth, ppose = prev
        if desc is None or pdesc is None or len(kps) < 8:
            return None
        matches = matcher.match(pdesc, desc)
        if len(matches) < cfg.min_pnp_inliers:
            return None
        h, w = pdepth.shape
        obj, img, cur_uv = [], [], []
        for m in matches:
            u, v = pkps[m.queryIdx].pt
            z = _sample_depth_bilinear(pdepth, u, v)
            if z <= 0:
                continue
            obj.append([(u - K.cx) * z / K.fx, (v - K.cy) * z / K.fy, z])
            img.append(kps[m.trainIdx].pt)
        if len(obj) < cfg.min_pnp_inliers:
            return None
        obj = np.asarray(obj) @ ppose[:3, :3].T + ppose[:3, 3]   # -> world
        img = np.asarray(img, np.float64)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            obj, img, K.K, None, reprojectionError=3.0, iterationsCount=300,
            confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < cfg.min_pnp_inliers:
            return None
        inl = inl[:, 0]
        rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], K.K, None, rvec, tvec)
        R, _ = cv2.Rodrigues(rvec)
        w2c = np.eye(4)
        w2c[:3, :3], w2c[:3, 3] = R, tvec[:, 0]
        pose = np.linalg.inv(w2c)
        # Scale-align the new depth map to the map's depth at inlier pixels.
        z_map = (obj[inl] @ R.T + tvec[:, 0])[:, 2]
        uv = img[inl].round().astype(int)
        uv[:, 0] = uv[:, 0].clip(0, w - 1)
        uv[:, 1] = uv[:, 1].clip(0, h - 1)
        z_new = depth[uv[:, 1], uv[:, 0]]
        good = (z_new > 0) & (z_map > 0)
        scale = float(np.median(z_map[good] / z_new[good])) if good.sum() >= 10 else 1.0
        if not 0.5 < scale < 2.0:
            scale = 1.0
        return pose, scale


def sky_mask(rgb: np.ndarray, v_min: int = 170, s_max: int = 60, grad_max: float = 12.0) -> np.ndarray:
    """Sky (overcast/fog or clear blue): bright, texture-less pixels that are unsaturated or
    blue, connected to the top edge. Metric depth models often put overcast sky *nearer* than buildings, so a
    depth cutoff alone can't remove it."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.0)
    grad = cv2.blur(cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), (7, 7))
    blue = (hsv[..., 0] >= 90) & (hsv[..., 0] <= 130)          # clear sky (OpenCV hue 0-180)
    cand = (hsv[..., 2] >= v_min) & ((hsv[..., 1] <= s_max) | blue) & (grad <= grad_max)
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, lab = cv2.connectedComponents(cand)
    top = np.unique(lab[0][lab[0] > 0])
    m = np.isin(lab, top).astype(np.uint8)
    return cv2.dilate(m, np.ones((5, 5), np.uint8)).astype(bool)


def frame_occluder_mask(rgb: np.ndarray, v_max: int = 90, min_height: float = 0.9,
                        max_width: float = 0.25) -> np.ndarray:
    """Window / door frames filmed through: a dark band (absolute, or relative to its row)
    running from the top edge to the bottom edge. Its depth bleeds into the background and
    leaves a pillar, so it's removed in image space."""
    h, w = rgb.shape[:2]
    v = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 2].astype(np.float32)
    bg = cv2.blur(v, (max(31, w // 8) | 1, 1))            # row-wise local background
    dark = ((v <= v_max) | (v < 0.6 * bg)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((9, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    m = np.zeros((h, w), np.uint8)
    for i in range(1, n):
        x, y, bw, bh, _ = st[i]
        if y == 0 and y + bh == h and bh >= min_height * h and bw <= max_width * w:
            # The depth model smears the frame's near depth ~1 bar-width to each side, and
            # the sliver between the frame and the image edge (another pane, seen in only a
            # frame or two) gets unreliable depth, so drop from the bar to the nearer edge.
            pad = max(4, int(bw))
            if x + bw / 2 < w / 2:
                m[:, :min(w, x + bw + pad)] = 1
            else:
                m[:, max(0, x - pad):] = 1
    return m.astype(bool)


def _sample_depth_bilinear(depth: np.ndarray, u: float, v: float) -> float:
    """Depth at sub-pixel (u, v); 0 if any of the 4 neighbours is invalid.

    ORB keypoints are sub-pixel; nearest-pixel lookup biased the lifted 3D points
    enough to accumulate ~1 cm/frame of VO drift even with perfect depth.
    """
    h, w = depth.shape
    x0, y0 = int(np.floor(u)), int(np.floor(v))
    if x0 < 0 or y0 < 0 or x0 + 1 >= w or y0 + 1 >= h:
        return 0.0
    q = depth[y0:y0 + 2, x0:x0 + 2]
    if (q <= 0).any():
        return 0.0
    a, b = u - x0, v - y0
    return float(q[0, 0] * (1 - a) * (1 - b) + q[0, 1] * a * (1 - b)
                 + q[1, 0] * (1 - a) * b + q[1, 1] * a * b)


def _has_open3d() -> bool:
    try:
        import open3d  # noqa: F401
        return True
    except Exception:
        return False


def _fuse_points(imgs, depths, poses, K, cfg):
    all_p, all_c = [], []
    for rgb, d, T in zip(imgs, depths, poses):
        p, uv = backproject(d, K, cfg.points_stride)
        uv = uv.astype(int)
        all_p.append(p @ T[:3, :3].T + T[:3, 3])
        all_c.append(rgb[uv[:, 1], uv[:, 0]])
    pts = np.concatenate(all_p)
    cols = np.concatenate(all_c)
    # Light voxel downsample (keep first point per 1 cm cell).
    key = np.floor(pts / 0.01).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    return pts[first].astype(np.float32), cols[first]


def _fuse_tsdf(imgs, depths, poses, K, cfg):
    """Sparse TSDF fusion with Open3D's tensor VoxelBlockGrid (CPU).

    Note: the legacy ``ScalableTSDFVolume`` returned empty clouds in our Open3D 0.20 /
    numpy 2.x / py3.13 env, so we use the tensor API (also the faster, maintained one).
    """
    import open3d as o3d
    import open3d.core as o3c

    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
        attr_channels=((1), (1), (3)),
        voxel_size=cfg.tsdf_voxel_m, block_resolution=16, block_count=cfg.tsdf_block_count)
    Kt = o3c.Tensor(K.K, o3c.float64)
    trunc_mult = cfg.tsdf_trunc_m / cfg.tsdf_voxel_m
    for rgb, d, T in zip(imgs, depths, poses):
        dt = o3d.t.geometry.Image(np.ascontiguousarray(d.astype(np.float32)))
        ct = o3d.t.geometry.Image(np.ascontiguousarray(rgb.astype(np.float32) / 255.0))
        E = o3c.Tensor(np.linalg.inv(T), o3c.float64)  # world -> camera
        blocks = vbg.compute_unique_block_coordinates(dt, Kt, E, 1.0, cfg.max_depth_m, trunc_mult)
        vbg.integrate(blocks, dt, ct, Kt, Kt, E, 1.0, cfg.max_depth_m, trunc_mult)
    pcd = vbg.extract_point_cloud(weight_threshold=cfg.tsdf_min_weight)
    pts = pcd.point.positions.numpy().astype(np.float32)
    cols = np.clip(pcd.point.colors.numpy() * 255, 0, 255).astype(np.uint8)
    return pts, cols


class _MultiViewStub(ReconstructionBackend):
    """Placeholder for DUSt3R/MASt3R (pairwise pointmaps + global alignment).

    Intentionally unimplemented in Phase 1: both need repo-installed code and
    ~1-2 GB checkpoints, and are slow on CPU even at 512px / <=16 frames.
    The contract: return a PointCloud in the first camera's OpenCV frame.
    """

    def reconstruct(self, frames, cfg):
        raise NotImplementedError(
            f"backend '{self.name}' is a Phase 1.5 stub. Implement reconstruct() returning a "
            "PointCloud(frame='opencv_camera'), or use --backend mono_depth_fusion.")


class Dust3rBackend(_MultiViewStub):
    name = "dust3r"


class Mast3rBackend(_MultiViewStub):
    name = "mast3r"


BACKENDS: dict[str, type[ReconstructionBackend]] = {
    "mono_depth_fusion": MonoDepthFusionBackend,
    "dust3r": Dust3rBackend,
    "mast3r": Mast3rBackend,
}


def get_backend(name: str, **kwargs) -> ReconstructionBackend:
    try:
        return BACKENDS[name](**kwargs)
    except KeyError as e:
        raise ValueError(f"unknown backend {name!r}; available: {sorted(BACKENDS)}") from e
