"""Toy-brick video: every frame rebuilt from studded toy bricks, original audio kept.

Per frame: average colour per brick cell -> temporal smoothing (less flicker) -> snap to a
toy palette (with hysteresis, so a brick doesn't flip between two close colours) -> draw each
brick with a bevel and a round stud. No model, no GPU: a 20 s 1080p clip takes seconds.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class BrickStyle:
    bricks_across: int = 80           # brick columns across the frame width
    palette: np.ndarray | None = None  # (K,3) uint8 RGB; None = keep the frame's own colours
    smoothing: float = 0.5            # 0 = none; weight of the previous frame's brick colour
    reset_lab: float = 18.0           # a brick whose colour jumps more than this follows at once
    hysteresis_lab: float = 4.0       # keep the previous palette colour unless new one is this much closer
    saturation: float = 1.15          # toys are a little more vivid than life
    stud: bool = True


def _to_lab(rgb: np.ndarray) -> np.ndarray:
    """(...,3) uint8/float RGB -> float32 Lab (OpenCV scale: L 0-100)."""
    a = np.asarray(rgb, np.float32).reshape(-1, 1, 3) / 255.0
    return cv2.cvtColor(a, cv2.COLOR_RGB2LAB).reshape(np.shape(rgb))


def brick_tile(size: int, stud: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Multiplicative shade and additive highlight for one brick (size x size)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
    shade = np.ones((size, size), np.float32)
    add = np.zeros((size, size), np.float32)
    e = max(1, size // 10)                                  # bevel width
    shade[:e, :] = 1.25                                     # lit top edge
    shade[:, :e] = np.maximum(shade[:, :e], 1.15)           # lit left edge
    shade[-e:, :] = 0.62                                    # shadowed bottom edge
    shade[:, -e:] = np.minimum(shade[:, -e:], 0.72)         # shadowed right edge
    shade[-1:, :] = 0.45                                    # gap line between bricks
    shade[:, -1:] = 0.45
    if stud and size >= 8:
        c = size / 2 - 0.5
        r = size * 0.3
        d = np.hypot(xx - 0.5 - c, yy - 0.5 - c)
        ring = (d > r - 1.2) & (d < r + 1.2)
        inside = d <= r
        # Stud: lit top-left half of the rim, shadow on the bottom-right, a soft highlight.
        ang = (xx - c) + (yy - c)
        shade[ring & (ang < 0)] = 1.3
        shade[ring & (ang >= 0)] = 0.6
        shade[inside & ~ring] *= 1.06
        hl = np.exp(-(((xx - c + r * 0.35) ** 2 + (yy - c + r * 0.35) ** 2) / (2 * (r * 0.25) ** 2)))
        add += 40.0 * hl * inside
    return shade, add


class ToyBrickRenderer:
    """Stateful per-frame renderer (keeps last frame's bricks for smoothing)."""

    def __init__(self, width: int, height: int, style: BrickStyle | None = None):
        self.style = style or BrickStyle()
        self.w, self.h = width, height
        self.size = max(4, int(round(width / self.style.bricks_across)))
        self.cols = int(np.ceil(width / self.size))
        self.rows = int(np.ceil(height / self.size))
        shade, add = brick_tile(self.size, self.style.stud)
        self.shade = np.tile(shade, (self.rows, self.cols))[:height, :width, None]
        self.add = np.tile(add, (self.rows, self.cols))[:height, :width, None]
        self.pal_lab = _to_lab(self.style.palette) if self.style.palette is not None else None
        self.prev_lab = None
        self.prev_idx = None

    def _cells(self, rgb: np.ndarray) -> np.ndarray:
        pad = np.pad(rgb, ((0, self.rows * self.size - self.h), (0, self.cols * self.size - self.w), (0, 0)),
                     mode="edge")
        return cv2.resize(pad, (self.cols, self.rows), interpolation=cv2.INTER_AREA)

    def bricks(self, rgb: np.ndarray) -> np.ndarray:
        """(rows, cols, 3) uint8 brick colours for one RGB frame."""
        st = self.style
        cell = self._cells(rgb)
        if st.saturation != 1.0:
            hsv = cv2.cvtColor(cell, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[..., 1] = np.clip(hsv[..., 1] * st.saturation, 0, 255)
            cell = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        lab = _to_lab(cell)
        if self.prev_lab is not None and st.smoothing > 0:
            jump = np.linalg.norm(lab - self.prev_lab, axis=-1, keepdims=True) > st.reset_lab
            lab = np.where(jump, lab, st.smoothing * self.prev_lab + (1 - st.smoothing) * lab)
        self.prev_lab = lab
        if self.pal_lab is None:
            out = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB)
            return np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)
        dist = np.linalg.norm(lab[..., None, :] - self.pal_lab[None, None], axis=-1)   # (r,c,K)
        idx = dist.argmin(-1)
        if self.prev_idx is not None:
            keep = (np.take_along_axis(dist, self.prev_idx[..., None], -1)[..., 0]
                    <= dist.min(-1) + st.hysteresis_lab)
            idx = np.where(keep, self.prev_idx, idx)
        self.prev_idx = idx
        return self.style.palette[idx]

    def render(self, rgb: np.ndarray) -> np.ndarray:
        b = self.bricks(rgb)
        up = np.repeat(np.repeat(b, self.size, 0), self.size, 1)[: self.h, : self.w].astype(np.float32)
        return np.clip(up * self.shade + self.add, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ video I/O --

def probe(video: str | Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,avg_frame_rate,r_frame_rate:stream_side_data=rotation",
         "-of", "json", str(video)], capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = (int(x) for x in (s.get("avg_frame_rate") or s["r_frame_rate"]).split("/"))
    if num == 0 or den == 0:
        num, den = (int(x) for x in s["r_frame_rate"].split("/"))
    rot = 0
    for sd in s.get("side_data_list", []) or []:
        rot = int(sd.get("rotation", 0) or 0)
    w, h = int(s["width"]), int(s["height"])
    if rot % 180:
        w, h = h, w                       # ffmpeg auto-rotates on decode
    return {"width": w, "height": h, "fps": f"{num}/{den}", "fps_float": num / den}


def has_audio(video: str | Path) -> bool:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                          "stream=index", "-of", "csv=p=0", str(video)],
                         capture_output=True, text=True).stdout
    return bool(out.strip())


def stylize_video(src: str | Path, dst: str | Path, style: BrickStyle | None = None,
                  max_height: int | None = None, crf: int = 18, progress=None) -> dict:
    """Decode ``src`` with ffmpeg, render each frame, encode H.264 to ``dst`` with the
    original audio stream copied. No metadata (GPS, dates) is carried over."""
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        raise ValueError("output must differ from input")
    info = probe(src)
    w, h = info["width"], info["height"]
    if max_height and h > max_height:
        w, h = int(round(w * max_height / h / 2)) * 2, max_height
    w, h = w - w % 2, h - h % 2
    dst.parent.mkdir(parents=True, exist_ok=True)

    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(src), "-map", "0:v:0", "-vf", f"scale={w}:{h}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    audio = has_audio(src)
    enc_cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-r", info["fps"], "-i", "-"]
    if audio:
        enc_cmd += ["-i", str(src), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]
    enc_cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", "-map_metadata", "-1", "-map_chapters", "-1",
                "-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact", str(dst)]
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    r = ToyBrickRenderer(w, h, style)
    n, frame_bytes = 0, w * h * 3
    try:
        while True:
            buf = dec.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            enc.stdin.write(r.render(frame).tobytes())
            n += 1
            if progress and n % 30 == 0:
                progress(n)
    finally:
        enc.stdin.close()
        dec.stdout.close()
        dec.wait()
        enc.wait()
    if enc.returncode != 0:
        raise RuntimeError("ffmpeg encode failed")
    return {"path": str(dst), "frames": n, "width": w, "height": h, "fps": info["fps"],
            "brick_px": r.size, "bricks": f"{r.cols}x{r.rows}", "audio": audio}
