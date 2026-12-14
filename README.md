# video-to-world

**Turn a phone video into a toy-brick video, keeping the original audio.**

> **This is a basic, free, local version.** It shows the idea end to end, but the result is stop-motion
> (8 frames/s) with some flicker and drifting details. For smooth video, plug in a paid video model
> (fal.ai Wan VACE, Runway Aleph and others): see **[docs/paid-models.md](docs/paid-models.md)**.

### Look and feel (free model)

| Input frame | Reimagined by the free model |
|---|---|
| ![House input, frame 1](samples/house-a-input.jpg) | ![House as toy-brick diorama, frame 1](samples/house-a-toyworld.jpg) |
| ![House input, frame 2](samples/house-b-input.jpg) | ![House as toy-brick diorama, frame 2](samples/house-b-toyworld.jpg) |

Two frames from the same 20 s phone clip (a corner logo cropped out, no metadata). The layout carries over: house,
palm, lawn, walkway, car. Note the free model's limits: the black SUV comes out green in one frame and blue in
the other, and the house loses its glass balconies. A video model keeps objects consistent; see
[docs/paid-models.md](docs/paid-models.md).

Command used (on the 20 s clip; `--seconds 4` renders a short preview first):

```bash
v2w reimagine house.mp4 --seconds 4 \
  -s "a modern dark charcoal grey house with glass balconies, a palm tree on a green lawn, a concrete walkway, a black SUV, blue sky"
```

There are two ways to make a toy-brick video:

| | `v2w reimagine` (AI) | `v2w bricks` (filter) |
|---|---|---|
| Look | The scene is **redrawn as a toy-brick diorama**: toy house, studded lawn, toy car, same layout | Each frame becomes a studded brick mosaic of itself |
| How | Stable Diffusion 1.5 + depth ControlNet + LCM, run locally | Pure image processing |
| Speed (20 s clip, M1) | About 50 min at 8 redrawn frames/s (stop-motion) | About 30 s, all frames |
| Needs | `pip install -e '.[ai]'`; 3.6 GB of model weights on first use | ffmpeg only |

```bash
v2w reimagine my_clip.mov -s "a dark grey house, a palm tree on a green lawn, a black SUV"   # -> out/my_clip-toyworld.mp4
v2w reimagine my_clip.mov -s "..." --seconds 4      # quick preview first
v2w bricks my_clip.mov                              # -> out/my_clip-bricks.mp4
```

**How `reimagine` keeps it a video, not random pictures:** a depth map of each real frame guides the layout (ControlNet).
Every frame uses the same random seed, and each new frame starts from the previous *redrawn* frame, moved along the real
camera motion (optical flow, with a forward-backward check for occlusions). The `-s` text should name the main things and
their colours, or the model picks its own (a black house can come out red). The models are downloaded from Hugging Face on
first use and are not part of this repo: SD 1.5 (CreativeML OpenRAIL-M), ControlNet depth v1.1 (OpenRAIL), LCM-LoRA
(OpenRAIL++), Depth Anything V2 Small (Apache-2.0). Their licences allow open-source use but forbid some uses; read them before reusing outputs.
On Apple GPUs it runs in float32 (float16 produces black frames).

```
video ─▶ frames (ffmpeg) ─▶ brick colours per cell ─▶ smooth over time ─▶ (optional toy palette)
      ─▶ draw bevel + stud per brick ─▶ H.264 + original audio stream (copied, not re-encoded)
```

The repo also has an experimental **3D** path (video → depth → 3D scene as toy blocks or photo-textured, viewed in a
browser); see [3D scenes](#3d-scenes-experimental) below.

The 3D path is an open-source experiment: monocular depth (Depth Anything V2), feature-based visual odometry and
TSDF fusion, followed by a voxel stylizer. Use footage you filmed yourself or have the rights to.

## Quick start

```bash
pip install -e '.[dev]'                 # light install: numpy, opencv, trimesh, pydantic, typer (+ ffmpeg on PATH)
pytest -q                               # 47 tests, ~5 s (no model weights needed)
v2w sanitize my_clip.mov                # optional: strip GPS / phone model / dates first
v2w bricks my_clip.clean.mov            # toy-brick video with the original audio
```

### Toy-brick video options

| Option | Default | What it does |
|---|---|---|
| `--bricks N` | 80 | Bricks across the frame width. 40 = chunky, 120+ = fine |
| `--palette NAME` | `none` | `none` keeps the video's own colours (closest to the video); `toy_blocks` snaps to a 15-colour toy set |
| `--smoothing S` | 0.5 | Holds brick colours between frames to reduce flicker (0 = off) |
| `--no-studs` | | Flat tiles instead of studded bricks |
| `--max-height 720` | source | Smaller output |
| `-o out.mp4` | `out/<name>-bricks.mp4` | Output path |

Tested on a 20 s 1080p/30 fps phone clip: 600 of 600 frames, an identical audio stream (same checksum), about 31 s on a laptop CPU.
The output carries no location, device or date metadata.

## 3D scenes (experimental)

```bash
pip install -e '.[dev]'
pytest -q
v2w run --mock-scene                    # synthetic room, no model needed (<1 s)
v2w view out/scene-seed7-toy_blocks.html
```

### Your own video

```bash
pip install -e '.[recon]'               # + torch, transformers, open3d (weights download on first run)
v2w sanitize my_clip.mov                # strip GPS / phone model / dates -> my_clip.clean.mov
v2w run my_clip.clean.mov --scene indoor  --hfov 65 -o out/room.glb
v2w run my_clip.clean.mov --scene outdoor --hfov 65 --camera-height 1.6 -o out/street.glb
v2w view out/street.html                # or just double-click out/street.html
v2w export data/cache/.../scene-....ply --style blocks -o out/street-blocks.glb   # same scan, toy blocks
```

**Outputs** (in `out/`): `name.glb` (a standard 3D model that opens in Blender, Windows 3D Viewer, three.js and others),
`name.html` (the browser viewer, with the model built in, so a double-click opens it) and `name.report.json` (stats, scale and
camera position). `--style blocks` gives the toy-block version; add `--rbxlx` to also write a `.rbxlx` place file (blocks only).

### Filming tips
* Use the **1× lens** and pass its field of view with `--hfov` (most phone main cameras are about 63–70°; ultra-wide 0.5× lenses are about 90°).
* Move slowly. **Start on something detailed**, not a blank wall, and tilt down a little so the ground is in view.
* A slow pan from one spot works. Walking sideways gives real parallax and better 3D.
* Outdoors, say how high you held the phone with `--camera-height`; rain and fog can throw the depth scale off by 3×.

## Commands

| Command | What it does |
|---|---|
| `v2w reimagine VIDEO -s TEXT` | **Video → AI toy-brick world video** (local model), original audio |
| `v2w bricks VIDEO` | **Video → toy-brick mosaic video**, same length and original audio |
| `v2w sanitize VIDEO` | Copies the video without location, device or date metadata and extra metadata tracks (no re-encode). The input is untouched |
| `v2w run VIDEO` | The whole pipeline. Each stage is cached, so re-running with new styling takes seconds |
| `v2w ingest / reconstruct / export` | Run the stages one at a time |
| `v2w view OUT.html` | Serves `out/` on 127.0.0.1 and opens the viewer |
| `v2w themes` | Lists the styles (`toy_blocks` is the default; `storybook_pastel` is experimental) |

Useful options: `--style photo|blocks`, `--scene indoor|outdoor`, `--frames 32`, `--hfov`, `--camera-height`,
`--max-width 1024` (sharper photo textures, slower), `--voxel-size 0.25` (block size in m),
`--theme`, `--clear-radius`, `--fill-floor/--no-fill-floor`, `--rbxlx`.

## How it works

**Stage 1: reconstruction** (`pipeline/stage1_reconstruct/`), cached as `scene.ply`
1. **Keyframes:** N time bins, keeping the sharpest frame in each (Laplacian variance), resized to 512 px. Written as plain JPEGs with no metadata.
2. **Depth:** Depth Anything V2 *Metric* (Indoor ≤ 8 m, or Outdoor ≤ 100 m), rescaled for your lens versus the model's training camera
   (`tan(ref/2) / tan(hfov/2)`). Outdoor masks: **sky** (bright and flat or clear blue, touching the top edge; overcast sky is often predicted
   *nearer* than buildings), **window/door frames** filmed through, and a **4 % border margin**.
3. **Tracking:** ORB matches, then `solvePnPRansac` + LM refinement against the previous frame's depth. Sub-pixel depth lookup, a sensitive
   detector fallback on plain walls, retries against the last 3 frames, and splitting into segments (keeping the longest) instead of failing.
4. **Fusion:** Open3D TSDF (2 cm indoor, 8 cm outdoor), or plain points if Open3D is missing.

**Stage 2, photo style** (`stage2_stylize/photo_mesh.py`); default, no model involved
1. **Level and scale** as below, using the same scan.
2. **One surface per keyframe:** a grid every 4 px is lifted to 3D with that frame's depth and pose; the frame is its texture.
3. **Best frame per spot:** where several frames see the same surface, only the closest keeps it (sharpest pixels).
4. **Clean-up:** points that 2+ other frames see straight through are removed (ghost copies of thin things like palm trunks),
   and so are "rubber sheets" stretched across depth edges. Sky goes on a distant shell.
5. **Backdrop:** the first frame is also added whole, slightly behind, so seams show the right pixels.
6. **Export:** unlit, JPEG-textured `.glb`; the viewer opens at the first frame's camera with the same field of view
   and limits orbiting to about the range you filmed.

**Stage 2, blocks style** (`pipeline/stage2_stylize/`, `pipeline/exporters/`); no model involved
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
| `pipeline/video_style/reimagine.py` | AI reimagining: depth ControlNet + LCM img2img, motion-carried frames, audio copy |
| `pipeline/video_style/toy_bricks.py` | Toy-brick video: brick renderer, temporal smoothing, ffmpeg in/out with audio copy |
| `pipeline/cache.py` | Content-addressed cache (video fingerprint + parameter hash) |
| `pipeline/common/privacy.py` | Metadata detection and `sanitize_video` (FFmpeg stream copy) |
| `pipeline/common/coords.py` | Frame conversions, wall/floor-based "up" estimate, floor RANSAC |
| `pipeline/common/pointcloud.py` | `PointCloud` + PLY I/O with a coordinate-frame sidecar |
| `stage1_reconstruct/sampler.py` | Sharp keyframe sampling |
| `stage1_reconstruct/depth_estimator.py` | Depth model wrapper, sky/frame masks, `mono_depth_fusion` backend (`dust3r`/`mast3r` stubs) |
| `stage1_reconstruct/mock_generator.py` | Synthetic room for tests and demos |
| `stage2_stylize/photo_mesh.py` | Photo style: per-frame textured surfaces, best-frame choice, carving, backdrop |
| `stage2_stylize/voxelizer.py` | Leveling and camera-height scale (shared), voxels, clear radius |
| `stage2_stylize/scene_model.py` | Theme styling, floor fill, `StyledScene` |
| `stage2_stylize/greedy_mesher.py` | 3D greedy meshing |
| `stage2_stylize/theme_engine.py` | JSON theme schema and palette quantization |
| `exporters/glb_exporter.py` | Block and photo `.glb`, viewer page |
| `exporters/rbxlx_exporter.py` | Optional `.rbxlx` export |
| `configs/themes/*.json` | `toy_blocks`, `storybook_pastel`; add your own without code changes |

Conventions: right-handed, **+Y up**, meters (glTF's frame). The floor top is at `y = 0` and the footprint is centered on the origin.

## What to expect (honest limits)

**Photo style** looks like the video from where you filmed, and the opening view matches the first frame. Move further
away and it falls apart: the scene is a shell of what the camera saw, so the backs of things are missing, depth edges
stretch, and thin objects (palm fronds, wires) lose detail. Textures are only as sharp as the keyframes (512 px wide by default).

**Blocks style** is a stylized world, not a copy. Fine texture (roof tiles, gravel, text) is averaged into palette colours.
For both styles, single-camera depth only sees the front of things, so houses become facades and an object's back
is missing. Tracking drifts on long turns, which bends walls. A pan from one spot has no parallax, so its 3D comes entirely
from the depth model's guesses.

Results on real test clips:
* **Indoor**, 15 s handheld 360° pan on a 0.5× lens: a level 4.25 × 5 m room with a 2.75 m ceiling. 17 of 32 frames were tracked (blank walls split the track).
* **Outdoor**, 30 s 4K pan of a rainy street: 32 of 32 frames tracked, a level scene at 1.6 m eye height, 0.25 m blocks → about 20.6k blocks.
* **Outdoor photo**, 20 s walk toward a house on a 0.5× lens (`--hfov 98`): 31 of 31 frames tracked; about 46k textured
  triangles, a 1.9 MB `.glb`, built in about 3 s from the cached scan.

Ideas: DUSt3R/MASt3R backends (stubs registered) for multi-view geometry, loop closure, Gaussian splatting for
photo-real novel views, and more themes.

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
