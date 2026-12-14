# video-to-world

**Turn a phone video into a 3D toy-block world you can explore in your browser.** It runs on CPU only; no GPU or cloud is needed.

```
phone video ─▶ keyframes ─▶ depth per frame ─▶ camera tracking ─▶ 3D fusion
            ─▶ level + scale ─▶ voxels ─▶ toy-block palette ─▶ merged blocks ─▶ .glb + browser viewer
```

An open-source experiment: monocular depth (Depth Anything V2), feature-based visual odometry and
TSDF fusion, followed by a voxel stylizer. Use footage you filmed yourself or have the rights to.

## Quick start

```bash
pip install -e '.[dev]'                 # light install: numpy, opencv, trimesh, pydantic, typer
pytest -q                               # 38 tests, ~5 s
v2w run --mock-scene                    # synthetic room, no model needed (<1 s)
v2w view out/scene-seed7-toy_blocks.html
```

### Your own video

```bash
pip install -e '.[recon]'               # + torch, transformers, open3d (weights download on first run)
v2w sanitize my_clip.mov                # strip GPS / phone model / dates -> my_clip.clean.mov
v2w run my_clip.clean.mov --scene indoor  --hfov 65 -o out/room.glb
v2w run my_clip.clean.mov --scene outdoor --hfov 65 --camera-height 1.6 -o out/street.glb
v2w view out/street.html                # opens the 3D viewer at the filming position
```

**Outputs** (in `out/`): `name.glb` (a standard 3D model that opens in Blender, Windows 3D Viewer, three.js and others),
`name.html` (the browser viewer) and `name.report.json` (stats, scale and camera position). Add `--rbxlx` to also write a
`.rbxlx` place file; that's an optional extra export format.

### Filming tips
* Use the **1× lens** and pass its field of view with `--hfov` (most phone main cameras are about 63–70°; ultra-wide 0.5× lenses are about 90°).
* Move slowly. **Start on something detailed**, not a blank wall, and tilt down a little so the ground is in view.
* A slow pan from one spot works. Walking sideways gives real parallax and better 3D.
* Outdoors, say how high you held the phone with `--camera-height`; rain and fog can throw the depth scale off by 3×.

## Commands

| Command | What it does |
|---|---|
| `v2w sanitize VIDEO` | Copies the video without location, device or date metadata and extra metadata tracks (no re-encode). The input is untouched |
| `v2w run VIDEO` | The whole pipeline. Each stage is cached, so re-running with new styling takes seconds |
| `v2w ingest / reconstruct / export` | Run the stages one at a time |
| `v2w view OUT.html` | Serves `out/` on 127.0.0.1 and opens the viewer |
| `v2w themes` | Lists the styles (`toy_blocks` is the default; `storybook_pastel` is experimental) |

Useful options: `--scene indoor|outdoor`, `--frames 32`, `--hfov`, `--camera-height`, `--voxel-size 0.25` (block size in m),
`--theme`, `--clear-radius`, `--fill-floor/--no-fill-floor`, `--rbxlx`.

## How it works

**Stage 1: reconstruction** (`pipeline/stage1_reconstruct/`), cached as `scene.ply`
1. **Keyframes:** N time bins, keeping the sharpest frame in each (Laplacian variance), resized to 512 px. Written as plain JPEGs with no metadata.
2. **Depth:** Depth Anything V2 *Metric* (Indoor ≤ 8 m, or Outdoor ≤ 100 m), rescaled for your lens versus the model's training camera
   (`tan(ref/2) / tan(hfov/2)`). Outdoor masks: **sky** (bright, flat, touching the top edge; overcast sky is often predicted
   *nearer* than buildings), **window/door frames** filmed through, and a **4 % border margin**.
3. **Tracking:** ORB matches, then `solvePnPRansac` + LM refinement against the previous frame's depth. Sub-pixel depth lookup, a sensitive
   detector fallback on plain walls, retries against the last 3 frames, and splitting into segments (keeping the longest) instead of failing.
4. **Fusion:** Open3D TSDF (2 cm indoor, 8 cm outdoor), or plain points if Open3D is missing.

**Stage 2: stylize and export** (`pipeline/stage2_stylize/`, `pipeline/exporters/`); no model involved
1. **Level:** "up" is found from wall and floor orientations (works when the floor is barely visible), then fine-tuned on a believable floor plane.
2. **Scale (optional):** the camera height above the ground is set to `--camera-height`.
3. **Voxelize:** average colour per voxel, noise filter, majority smoothing, then snap colours to the theme palette in Lab space.
4. **Floor fill:** rooms with no visible floor get one under the scan's outline (outdoor scenes don't).
5. **Greedy meshing:** voxels merge into the fewest solid boxes (an exact partition, typically 4–50× fewer blocks).
6. **Export:** flat-shaded `.glb` plus a `<model-viewer>` page that opens at the camera viewpoint; optional `.rbxlx`.

## Layout

| Path | Role |
|---|---|
| `pipeline/cli.py` | CLI and scene presets (`indoor`, `outdoor`) |
| `pipeline/cache.py` | Content-addressed cache (video fingerprint + parameter hash) |
| `pipeline/common/privacy.py` | Metadata detection and `sanitize_video` (FFmpeg stream copy) |
| `pipeline/common/coords.py` | Frame conversions, wall/floor-based "up" estimate, floor RANSAC |
| `pipeline/common/pointcloud.py` | `PointCloud` + PLY I/O with a coordinate-frame sidecar |
| `stage1_reconstruct/sampler.py` | Sharp keyframe sampling |
| `stage1_reconstruct/depth_estimator.py` | Depth model wrapper, sky/frame masks, `mono_depth_fusion` backend (`dust3r`/`mast3r` stubs) |
| `stage1_reconstruct/mock_generator.py` | Synthetic room for tests and demos |
| `stage2_stylize/voxelizer.py` | Voxels, camera-height scale, clear radius |
| `stage2_stylize/scene_model.py` | Theme styling, floor fill, `StyledScene` |
| `stage2_stylize/greedy_mesher.py` | 3D greedy meshing |
| `stage2_stylize/theme_engine.py` | JSON theme schema and palette quantization |
| `exporters/glb_exporter.py` | `.glb` and viewer page |
| `exporters/rbxlx_exporter.py` | Optional `.rbxlx` export |
| `configs/themes/*.json` | `toy_blocks`, `storybook_pastel`; add your own without code changes |

Conventions: right-handed, **+Y up**, meters (glTF's frame). The floor top is at `y = 0` and the footprint is centered on the origin.

## What to expect (honest limits)

This produces a **blocky, stylized** world, not a photo-real copy. Fine texture (roof tiles, gravel, text) is averaged
away into palette colours. Single-camera depth only sees the front of things, so houses become facades and an object's back
is missing. Tracking drifts on long turns, which bends walls. A pan from one spot has no parallax, so its 3D comes entirely
from the depth model's guesses.

Results on real test clips:
* **Indoor**, 15 s handheld 360° pan on a 0.5× lens: a level 4.25 × 5 m room with a 2.75 m ceiling. 17 of 32 frames were tracked (blank walls split the track).
* **Outdoor**, 30 s 4K pan of a rainy street: 32 of 32 frames tracked, a level scene at 1.6 m eye height, 0.25 m blocks → about 20.6k blocks.

Ideas: DUSt3R/MASt3R backends (stubs registered) for multi-view geometry, loop closure, a photo-textured mesh export,
and more themes.

## Privacy

Phone videos embed **GPS location**, phone model and capture times. `v2w sanitize` removes them all without re-encoding;
`ingest` warns when a clip still carries them. Keyframes, caches and outputs never contain metadata. `data/input/`,
`data/cache/` and `out/` are git-ignored, so your footage and results stay local.

## Models and licenses

Code: MIT (see `LICENSE`). Depth weights download from Hugging Face at runtime and are never stored in this repo:
`depth-anything/Depth-Anything-V2-Metric-{Indoor,Outdoor}-Small-hf`. The upstream Depth Anything V2 repo lists the
**Small** model as Apache-2.0 and the Base/Large/Giant models as CC-BY-NC-4.0 (non-commercial). The metric Small cards don't
state a license themselves, so check before reusing them in anything commercial.
The optional `.rbxlx` exporter writes a public file format; this project isn't affiliated with or endorsed by Roblox Corporation.

## Notes

* macOS: Open3D 0.20 needs `brew install libusb` to import.
* `v2w sanitize` needs FFmpeg (`brew install ffmpeg`).
* Untuned so far: the flying-pixel threshold (8 % relative depth gradient), TSDF min-weight 0.5, and the sky-mask thresholds.
