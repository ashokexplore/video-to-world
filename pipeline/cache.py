"""Content-addressed cache paths so slow Stage 1 work is never repeated."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

DEFAULT_CACHE = Path("data/cache")


def _video_fingerprint(video: Path) -> str:
    h = hashlib.sha1()
    size = video.stat().st_size
    h.update(str(size).encode())
    with open(video, "rb") as f:
        h.update(f.read(1 << 20))
        if size > 2 << 20:
            f.seek(-(1 << 20), 2)
            h.update(f.read())
    return h.hexdigest()


def params_hash(**params) -> str:
    return hashlib.sha1(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:8]


def video_cache_dir(video: Path, cache_root: Path = DEFAULT_CACHE) -> Path:
    return Path(cache_root) / f"{video.stem}-{_video_fingerprint(video)[:10]}"


def frames_dir(video: Path, num_frames: int, max_width: int, cache_root: Path = DEFAULT_CACHE) -> Path:
    return video_cache_dir(video, cache_root) / f"frames-{params_hash(n=num_frames, w=max_width)}"


def scene_ply_path(frames: Path, backend: str, recon_params: dict) -> Path:
    return frames.parent / f"scene-{backend}-{frames.name[7:]}-{params_hash(**recon_params)}.ply"


def mock_scene_path(cache_root: Path = DEFAULT_CACHE, seed: int = 7) -> Path:
    return Path(cache_root) / "mock_room" / f"scene-seed{seed}.ply"
