"""Keyframe sampling: pick N sharp, temporally spread frames and resize to max_width."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Keyframe:
    index: int          # source frame index
    time_s: float
    sharpness: float    # variance of Laplacian (higher = sharper)
    path: str           # saved JPEG (relative to the frames dir)


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def resize_max_width(img: np.ndarray, max_width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= max_width:
        return img
    nh = int(round(h * max_width / w))
    return cv2.resize(img, (max_width, nh), interpolation=cv2.INTER_AREA)


def sample_keyframes(
    video_path: str | Path,
    out_dir: str | Path,
    num_frames: int = 16,
    max_width: int = 512,
    candidates_per_bin: int = 4,
) -> list[Keyframe]:
    """Split the clip into ``num_frames`` equal time bins; keep the sharpest of
    ``candidates_per_bin`` evenly spaced candidates in each bin.

    Writes ``frame_XXX.jpg`` + ``keyframes.json`` into ``out_dir``.
    """
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if total <= 0:
        # Some containers don't report a count; decode once to count.
        total = 0
        while cap.grab():
            total += 1
        cap.release()
        cap = cv2.VideoCapture(str(video_path))
    num_frames = max(1, min(num_frames, total))

    edges = np.linspace(0, total, num_frames + 1)
    wanted: dict[int, int] = {}  # frame index -> bin
    for b in range(num_frames):
        lo, hi = int(edges[b]), max(int(edges[b]) + 1, int(edges[b + 1]))
        for fi in np.unique(np.linspace(lo, hi - 1, candidates_per_bin).round().astype(int)):
            wanted[int(fi)] = b

    best: dict[int, tuple[float, int, np.ndarray]] = {}
    fi = 0
    last = max(wanted)
    while fi <= last:
        ok = cap.grab()
        if not ok:
            break
        if fi in wanted:
            ok, frame = cap.retrieve()
            if ok:
                small = resize_max_width(frame, max_width)
                s = sharpness(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
                b = wanted[fi]
                if b not in best or s > best[b][0]:
                    best[b] = (s, fi, small)
        fi += 1
    cap.release()

    for old in out_dir.glob("frame_*.jpg"):
        old.unlink()
    frames: list[Keyframe] = []
    for k, b in enumerate(sorted(best)):
        s, idx, img = best[b]
        name = f"frame_{k:03d}.jpg"
        cv2.imwrite(str(out_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        frames.append(Keyframe(index=idx, time_s=round(idx / fps, 4), sharpness=round(s, 2), path=name))
    (out_dir / "keyframes.json").write_text(json.dumps(
        {"video": str(video_path), "fps": fps, "total_frames": total, "max_width": max_width,
         "frames": [asdict(f) for f in frames]}, indent=2))
    return frames


def load_keyframes(frames_dir: str | Path) -> list[tuple[Keyframe, np.ndarray]]:
    """Returns [(Keyframe, RGB uint8 image)]."""
    frames_dir = Path(frames_dir)
    manifest = json.loads((frames_dir / "keyframes.json").read_text())
    out = []
    for f in manifest["frames"]:
        kf = Keyframe(**f)
        bgr = cv2.imread(str(frames_dir / kf.path), cv2.IMREAD_COLOR)
        out.append((kf, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    return out
