"""AI reimagining: each frame redrawn as a toy-brick world by an image model, audio kept.

Per frame (at ``fps``, stop-motion style):
  1. depth map of the real frame (Depth Anything V2 Small) -> ControlNet keeps the layout;
  2. init image = the previous *styled* frame warped along the real camera motion (optical
     flow), blended with the real frame -> bricks persist instead of being re-invented;
  3. Stable Diffusion 1.5 img2img + depth ControlNet + LCM (few steps), same seed every frame;
  4. frames are encoded at ``fps`` with the source's audio stream copied unchanged.

Models (downloaded on first use, not part of this repo; check each licence before reuse):
  stable-diffusion-v1-5/stable-diffusion-v1-5 (CreativeML OpenRAIL-M),
  lllyasviel/control_v11f1p_sd15_depth (OpenRAIL), latent-consistency/lcm-lora-sdv1-5 (OpenRAIL++),
  depth-anything/Depth-Anything-V2-Small-hf (Apache-2.0).
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SD_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CONTROLNET = "lllyasviel/control_v11f1p_sd15_depth"
LCM_LORA = "latent-consistency/lcm-lora-sdv1-5"
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"

TOY_PROMPT = ("toy brick diorama built from plastic interlocking toy bricks with studs, {scene}, "
              "glossy plastic, tilt-shift macro photo, highly detailed")
NEGATIVE = "photo of a real place, realistic, blurry, deformed, text, watermark, logo, signature"


@dataclass
class ReimagineStyle:
    scene: str = "a street scene"     # describe the video's main things and colours
    prompt: str = TOY_PROMPT
    negative: str = NEGATIVE
    fps: float = 8.0
    width: int = 640                  # multiple of 8; height follows the video's aspect
    steps: int = 8                    # LCM needs 4-8
    strength: float = 0.85            # how far to move from the init image (higher = more toy)
    guidance: float = 2.0             # LCM works with low guidance
    control: float = 0.9              # depth ControlNet weight (keeps the layout)
    carry: float = 0.35               # weight of the warped previous styled frame in the init
    color_anchor: float = 0.7         # pull the init's colours (not its detail) back to the real frame
    seed: int = 7

    @property
    def text(self) -> str:
        return self.prompt.format(scene=self.scene)


def _device():
    import torch

    if torch.backends.mps.is_available():
        return "mps", torch.float32      # float16 on Apple GPUs overflows to NaN (black frames)
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


class Reimaginer:
    def __init__(self, style: ReimagineStyle | None = None):
        import torch
        from diffusers import (ControlNetModel, LCMScheduler,
                               StableDiffusionControlNetImg2ImgPipeline)
        from transformers import pipeline as hf_pipeline

        self.style = style or ReimagineStyle()
        self.device, dtype = _device()
        # The fp16 weight files are half the download; they are upcast when dtype is float32.
        cn = ControlNetModel.from_pretrained(CONTROLNET, torch_dtype=dtype)
        pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
            SD_MODEL, controlnet=cn, torch_dtype=dtype, variant="fp16",
            safety_checker=None, requires_safety_checker=False)
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        pipe.load_lora_weights(LCM_LORA)
        pipe.fuse_lora()
        pipe.set_progress_bar_config(disable=True)
        pipe.enable_attention_slicing()
        self.pipe = pipe.to(self.device)
        self.depth = hf_pipeline("depth-estimation", model=DEPTH_MODEL, device=self.device)
        self.torch = torch
        self.prev_out = None      # previous styled frame (RGB uint8)
        self.prev_src = None      # previous source frame (gray)

    def depth_image(self, rgb: np.ndarray):
        from PIL import Image

        res = self.depth(Image.fromarray(rgb))
        pd = res.get("predicted_depth")
        # Relative Depth Anything output is inverse depth (near = large), as ControlNet expects.
        d = (pd.squeeze().float().cpu().numpy() if pd is not None
             else np.asarray(res["depth"], np.float32))
        d = cv2.resize(d, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
        d = (d - d.min()) / max(1e-6, d.max() - d.min())          # near = bright (inverse depth)
        g = (d * 255).astype(np.uint8)
        return Image.fromarray(np.stack([g] * 3, -1))

    def _warp_prev(self, gray: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Previous styled frame moved along the real motion, plus a validity mask."""
        if self.prev_out is None:
            return None, None
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        fwd = dis.calc(gray, self.prev_src, None)                 # current -> previous
        bwd = dis.calc(self.prev_src, gray, None)
        h, w = gray.shape
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        mx, my = gx + fwd[..., 0], gy + fwd[..., 1]
        warped = cv2.remap(self.prev_out, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        back = cv2.remap(bwd, mx, my, cv2.INTER_LINEAR)
        err = np.linalg.norm(fwd + back, axis=-1)                  # forward-backward check
        inside = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
        valid = (err < 1.5) & inside
        valid = cv2.GaussianBlur(valid.astype(np.float32), (9, 9), 0)
        return warped, valid

    def frame(self, rgb: np.ndarray) -> np.ndarray:
        from PIL import Image

        st = self.style
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        warped, valid = self._warp_prev(gray)
        if warped is None:
            init = rgb
        else:
            a = (st.carry * valid)[..., None]
            init = (a * warped + (1 - a) * rgb).astype(np.uint8)
            if st.color_anchor > 0:
                init = anchor_colors(init, rgb, st.color_anchor)
        gen = self.torch.Generator("cpu").manual_seed(st.seed)   # same noise every frame
        out = self.pipe(prompt=st.text, negative_prompt=st.negative, image=Image.fromarray(init),
                        control_image=self.depth_image(rgb), num_inference_steps=st.steps,
                        strength=st.strength, guidance_scale=st.guidance,
                        controlnet_conditioning_scale=st.control, generator=gen,
                        height=rgb.shape[0], width=rgb.shape[1]).images[0]
        out = np.asarray(out.convert("RGB"))
        self.prev_out, self.prev_src = out, gray
        return out


def anchor_colors(img: np.ndarray, ref: np.ndarray, weight: float, blur: int = 31) -> np.ndarray:
    """Blend ``img``'s colour (Lab a/b, blurred) toward ``ref``'s, keeping ``img``'s brightness
    detail. Stops slow colour drift when each frame starts from the previous styled frame
    (a lawn that slowly greys, a car that turns green) without undoing its toy shapes."""
    li = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    lr = cv2.cvtColor(ref, cv2.COLOR_RGB2LAB).astype(np.float32)
    k = (blur | 1, blur | 1)
    for c in (1, 2):
        low_i = cv2.GaussianBlur(li[..., c], k, 0)
        low_r = cv2.GaussianBlur(lr[..., c], k, 0)
        li[..., c] += weight * (low_r - low_i)
    return cv2.cvtColor(np.clip(li, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def _probe_size(video: Path) -> tuple[int, int]:
    from pipeline.video_style.toy_bricks import probe

    i = probe(video)
    return i["width"], i["height"]


def reimagine_video(src: str | Path, dst: str | Path, style: ReimagineStyle | None = None,
                    max_seconds: float | None = None, progress=None) -> dict:
    """Decode ``src`` at style.fps, redraw every frame, encode with the original audio."""
    from pipeline.video_style.toy_bricks import has_audio

    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        raise ValueError("output must differ from input")
    st = style or ReimagineStyle()
    sw, sh = _probe_size(src)
    w = st.width - st.width % 8
    h = int(round(w * sh / sw / 8)) * 8
    r = Reimaginer(st)
    dst.parent.mkdir(parents=True, exist_ok=True)

    dec_cmd = ["ffmpeg", "-v", "error", "-i", str(src)]
    if max_seconds:
        dec_cmd += ["-t", str(max_seconds)]
    dec_cmd += ["-map", "0:v:0", "-vf", f"fps={st.fps},scale={w}:{h}:flags=area",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    audio = has_audio(src)
    enc_cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-r", str(st.fps), "-i", "-"]
    if audio:
        enc_cmd += ["-i", str(src), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy", "-shortest"]
    # Upscale 2x for playback; keep the stop-motion frame rate (each drawing held ~0.1 s).
    enc_cmd += ["-vf", "scale=iw*2:ih*2:flags=lanczos", "-c:v", "libx264", "-crf", "18",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-map_metadata", "-1",
                "-map_chapters", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact",
                "-flags:a", "+bitexact", str(dst)]
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)
    n, nbytes, t0 = 0, w * h * 3, time.perf_counter()
    try:
        while True:
            buf = dec.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            out = r.frame(np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy())
            enc.stdin.write(out.tobytes())
            n += 1
            if progress:
                progress(n, time.perf_counter() - t0)
    finally:
        enc.stdin.close()
        dec.stdout.close()
        dec.wait()
        enc.wait()
    if enc.returncode != 0:
        raise RuntimeError("ffmpeg encode failed")
    return {"path": str(dst), "frames": n, "fps": st.fps, "size": f"{w * 2}x{h * 2}",
            "audio": audio, "seconds": round(time.perf_counter() - t0, 1)}
