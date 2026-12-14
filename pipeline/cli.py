"""Typer CLI.

    v2w ingest VIDEO                      # keyframes -> data/cache/...
    v2w reconstruct VIDEO | --mock-scene  # Stage 1 -> cached scene.ply
    v2w export SCENE.ply                  # Stage 2 -> .glb + viewer .html (+ optional .rbxlx)
    v2w run VIDEO | --mock-scene          # everything, reusing caches
    v2w sanitize VIDEO                    # strip GPS/device/date metadata (no re-encode)
    v2w view out/scene.html               # open the 3D viewer in your browser
    v2w themes                            # list theme packs
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import typer

from pipeline import cache

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Phone video -> 3D -> toy-block world (.glb + browser viewer). CPU only.")
log = logging.getLogger("v2w")


@app.callback()
def _main(verbose: bool = typer.Option(False, "--verbose", "-v")):
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")


def _echo(msg: str):
    typer.echo(msg, err=True)


# ---------------------------------------------------------------- stage 1 ---

def _warn_sensitive(video: Path) -> None:
    """Keyframes never carry metadata, but remind the user before they share the clip."""
    from pipeline.common.privacy import find_sensitive_metadata

    try:
        found = find_sensitive_metadata(video)
    except Exception:  # ffprobe missing or unreadable container: nothing to report
        return
    if found:
        _echo(f"[privacy] {video.name} carries {', '.join(sorted(found))[:120]}; "
              f"run `v2w sanitize {video}` before sharing it")


def _ingest(video: Path, frames: int, max_width: int, cache_root: Path, force: bool) -> Path:
    from pipeline.stage1_reconstruct.sampler import sample_keyframes

    out = cache.frames_dir(video, frames, max_width, cache_root)
    if (out / "keyframes.json").exists() and not force:
        _echo(f"[ingest] cache hit: {out}")
        return out
    _warn_sensitive(video)
    t = time.perf_counter()
    kfs = sample_keyframes(video, out, num_frames=frames, max_width=max_width)
    _echo(f"[ingest] {len(kfs)} keyframes -> {out} ({time.perf_counter() - t:.1f}s)")
    return out


def _reconstruct(video: Optional[Path], mock_scene: bool, frames: int, max_width: int,
                 backend: str, model_id: Optional[str], hfov: float, fusion: str,
                 cache_root: Path, force: bool, scene: str = "indoor",
                 max_depth: Optional[float] = None) -> Path:
    from pipeline.common.pointcloud import write_ply

    if mock_scene:
        from pipeline.stage1_reconstruct.mock_generator import write_mock_scene

        out = cache.mock_scene_path(cache_root)
        if out.exists() and not force:
            _echo(f"[reconstruct] cache hit: {out}")
            return out
        t = time.perf_counter()
        write_mock_scene(out)
        _echo(f"[reconstruct] mock room -> {out} ({time.perf_counter() - t:.2f}s)")
        return out

    if video is None:
        raise typer.BadParameter("pass a VIDEO or --mock-scene")
    from pipeline.stage1_reconstruct.depth_estimator import (
        DepthAnythingV2, ReconConfig, get_backend)
    from pipeline.stage1_reconstruct.sampler import load_keyframes

    fdir = _ingest(video, frames, max_width, cache_root, force=False)
    # "algo" bumps whenever reconstruction logic changes, so stale cached scenes aren't reused.
    if scene not in SCENE_PRESETS:
        raise typer.BadParameter(f"--scene must be one of {sorted(SCENE_PRESETS)}")
    preset = SCENE_PRESETS[scene]
    model_id = model_id or preset["model"]
    max_depth = max_depth or preset["max_depth_m"]
    params = {"model": model_id, "hfov": hfov, "fusion": fusion, "algo": 2}
    if scene == "outdoor":
        params["algo_outdoor"] = 6          # sky mask + window-frame mask + 100 m range
    if scene != "indoor" or max_depth != preset["max_depth_m"]:
        params.update(scene=scene, max_depth=max_depth)   # keeps existing indoor cache keys
    out = cache.scene_ply_path(fdir, backend, params)
    if out.exists() and not force:
        _echo(f"[reconstruct] cache hit: {out}")
        return out
    kwargs = {}
    if backend == "mono_depth_fusion":
        kwargs["depth_model"] = DepthAnythingV2(model_id)
    be = get_backend(backend, **kwargs)
    t = time.perf_counter()
    kfs = load_keyframes(fdir)
    pc = be.reconstruct([(kf.index, img) for kf, img in kfs], ReconConfig(
        hfov_deg=hfov, fusion=fusion, max_depth_m=max_depth,
        tsdf_voxel_m=preset["tsdf_voxel_m"], tsdf_trunc_m=preset["tsdf_trunc_m"],
        min_depth_m=preset.get("min_depth_m", 0.1), mask_sky=preset.get("mask_sky", False),
        mask_occluders=preset.get("mask_occluders", False),
        border_margin=preset.get("border_margin", 0.0)))
    pc.meta["scene"] = scene
    write_ply(out, pc)
    _echo(f"[reconstruct] {len(pc):,} points ({pc.meta.get('fusion')}, "
          f"{len(pc.meta.get('frames_used', []))}/{len(kfs)} frames posed) -> {out} "
          f"({time.perf_counter() - t:.1f}s)")
    return out


# ---------------------------------------------------------------- stage 2 ---

def _export(ply: Path, theme_name: str, voxel_size: Optional[float], studs_per_meter: Optional[float],
            min_points: int, out: Optional[Path], rbxlx: bool,
            camera_height: Optional[float] = None, fill_floor: Optional[bool] = None,
            clear_radius: float = 0.0) -> dict:
    from pipeline.common.pointcloud import read_ply
    from pipeline.exporters.glb_exporter import export_glb, write_preview_html
    from pipeline.exporters.rbxlx_exporter import export_rbxlx
    from pipeline.stage2_stylize.scene_model import stylize
    from pipeline.stage2_stylize.theme_engine import load_theme
    from pipeline.stage2_stylize.voxelizer import voxelize

    t = time.perf_counter()
    theme = load_theme(theme_name)
    if theme.status == "stub":
        _echo(f"[export] note: theme '{theme.name}' is a stub (Phase 2 placeholder values)")
    pc = read_ply(ply)
    grid = voxelize(pc, voxel_size or theme.voxel_size_m, min_points=min_points,
                    camera_height=camera_height, clear_radius=clear_radius)
    if "scale_applied" in grid.meta:
        _echo(f"[export] scale x{grid.meta['scale_applied']}: camera measured "
              f"{grid.meta['camera_height_measured_m']} m above ground -> {camera_height} m")
    if fill_floor is None:                     # rooms need a synthetic floor; streets have ground
        fill_floor = pc.meta.get("scene", "indoor") != "outdoor"
    scene = stylize(grid, theme, fill_floor=fill_floor)
    out = out or Path("out") / f"{ply.stem}-{theme.name}.glb"
    if out.suffix.lower() == ".rbxlx":          # `-o x.rbxlx` still works and implies --rbxlx
        rbxlx = True
    base = out.with_suffix("")
    lo = np.min([scene.box_world_min_max(b)[0] for b in scene.boxes], axis=0) if scene.boxes else np.zeros(3)
    hi = np.max([scene.box_world_min_max(b)[1] for b in scene.boxes], axis=0) if scene.boxes else np.zeros(3)
    report = {**scene.stats, "theme": theme.name, "blocks": len(scene.boxes),
              "bounds_m": {"min": lo.round(2).tolist(), "max": hi.round(2).tolist()}}
    g = export_glb(scene, base.with_suffix(".glb"))
    report["glb"] = str(g)
    eye = target = None
    if scene.viewpoint is not None and scene.boxes:
        # Open the viewer where the video was filmed from, looking at the scene's middle.
        eye = np.asarray(scene.viewpoint, float)
        mid = (np.array([scene.box_world_min_max(b)[0] for b in scene.boxes]) +
               np.array([scene.box_world_min_max(b)[1] for b in scene.boxes])).mean(0) / 2
        flat = np.array([mid[0] - eye[0], 0.0, mid[2] - eye[2]])
        dist = float(np.linalg.norm(flat))
        if dist > 1e-3:
            target = eye + flat / dist * min(dist, 10.0)
            target[1] = eye[1] * 0.8
        else:
            eye = None
    report["viewer_html"] = str(write_preview_html(
        g, f"{len(scene.boxes):,} blocks, {report['voxels']:,} voxels, theme {theme.display_name}",
        eye=eye, target=target))
    if rbxlx:
        rb = export_rbxlx(scene, base.with_suffix(".rbxlx"), studs_per_meter)
        report["rbxlx"] = {k: rb[k] for k in ("path", "parts", "bounds_studs", "spawn_studs",
                                                 "spawn_on_floor") if k in rb}
    report["path"] = report["glb"]
    report["input_points"] = len(pc)
    for k in ("scale_applied", "camera_height_measured_m", "camera_world_m"):
        if k in grid.meta:
            report[k] = grid.meta[k]
    report["seconds"] = round(time.perf_counter() - t, 3)
    base.with_suffix(".report.json").write_text(json.dumps(report, indent=2))
    extra = f" + {report['rbxlx']['path']}" if rbxlx else ""
    _echo(f"[export] {report['voxels']:,} voxels -> {report['blocks']:,} blocks "
          f"(x{report['reduction_ratio']} reduction) -> {report['glb']}{extra} ({report['seconds']}s)")
    _echo(f"[export] view it:  v2w view {report['viewer_html']}")
    return report


# ---------------------------------------------------------------- commands --

FramesOpt = typer.Option(16, "--frames", "-n", min=2, max=40, help="Keyframes to sample (15-20 max on CPU).")
WidthOpt = typer.Option(512, "--max-width", help="Resize keyframes to this width.")
CacheOpt = typer.Option(cache.DEFAULT_CACHE, "--cache-dir")
BackendOpt = typer.Option("mono_depth_fusion", "--backend", help="mono_depth_fusion | dust3r | mast3r")
ModelOpt = typer.Option(None, "--model-id", help="HF depth model id (default: DA-V2 Metric Indoor Small).")
HfovOpt = typer.Option(65.0, "--hfov", help="Horizontal FOV in degrees (guess if unknown).")
FusionOpt = typer.Option("auto", "--fusion", help="auto | tsdf | points")
SceneOpt = typer.Option("indoor", "--scene",
                        help="indoor (rooms, <=8 m) | outdoor (streets/yards, metric-outdoor model, <=40 m)")
CamHOpt = typer.Option(None, "--camera-height",
                       help="Meters the phone was held above the ground; rescales the scene to match.")
ClearOpt = typer.Option(0.0, "--clear-radius",
                        help="Remove geometry within this many meters of the camera (window frames).")
FillFloorOpt = typer.Option(None, "--fill-floor/--no-fill-floor",
                            help="Add floor where the scan has none (default: indoor yes, outdoor no).")
MaxDepthOpt = typer.Option(None, "--max-depth", help="Drop depth beyond this many meters (default per --scene).")

SCENE_PRESETS = {
    "indoor": {"model": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
               "max_depth_m": 8.0, "tsdf_voxel_m": 0.02, "tsdf_trunc_m": 0.08},
    # Outdoor: far surfaces are seen at coarse resolution anyway; 8 cm TSDF keeps memory sane
    # over a 40 m street, and sky/mountains beyond max_depth are dropped.
    "outdoor": {"model": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
                "max_depth_m": 100.0, "tsdf_voxel_m": 0.08, "tsdf_trunc_m": 0.32,
                "min_depth_m": 1.0, "mask_sky": True, "mask_occluders": True,
                "border_margin": 0.04},
}
ThemeOpt = typer.Option("toy_blocks", "--theme", "-t")
VoxelOpt = typer.Option(None, "--voxel-size", help="Meters per voxel (default from theme).")
SpmOpt = typer.Option(None, "--studs-per-meter", help="Default from theme (3-4).")
MinPtsOpt = typer.Option(3, "--min-points", help="Drop voxels with fewer points (noise).")
RbxlxOpt = typer.Option(False, "--rbxlx/--no-rbxlx",
                        help="Also write a Roblox .rbxlx place file (optional extra format).")


@app.command()
def ingest(video: Path = typer.Argument(..., exists=True, dir_okay=False),
           frames: int = FramesOpt, max_width: int = WidthOpt,
           cache_dir: Path = CacheOpt, force: bool = typer.Option(False, "--force")):
    """Sample sharp keyframes from a video into the cache."""
    typer.echo(_ingest(video, frames, max_width, cache_dir, force))


@app.command()
def reconstruct(video: Optional[Path] = typer.Argument(None, exists=True, dir_okay=False),
                mock_scene: bool = typer.Option(False, "--mock-scene", help="Synthetic room, no model."),
                frames: int = FramesOpt, max_width: int = WidthOpt, backend: str = BackendOpt,
                model_id: Optional[str] = ModelOpt, hfov: float = HfovOpt, fusion: str = FusionOpt,
                scene: str = SceneOpt, max_depth: Optional[float] = MaxDepthOpt,
                cache_dir: Path = CacheOpt, force: bool = typer.Option(False, "--force")):
    """Stage 1: video (or --mock-scene) -> cached scene .ply."""
    typer.echo(_reconstruct(video, mock_scene, frames, max_width, backend, model_id, hfov,
                            fusion, cache_dir, force, scene, max_depth))


@app.command()
def export(ply: Path = typer.Argument(..., exists=True, dir_okay=False),
           theme: str = ThemeOpt, voxel_size: Optional[float] = VoxelOpt,
           studs_per_meter: Optional[float] = SpmOpt, min_points: int = MinPtsOpt,
           out: Optional[Path] = typer.Option(None, "--out", "-o"), rbxlx: bool = RbxlxOpt,
           camera_height: Optional[float] = CamHOpt, fill_floor: Optional[bool] = FillFloorOpt,
           clear_radius: float = ClearOpt):
    """Stage 2: .ply -> voxels -> greedy blocks -> themed .glb + viewer (+ optional .rbxlx)."""
    typer.echo(json.dumps(_export(ply, theme, voxel_size, studs_per_meter, min_points, out, rbxlx,
                                  camera_height, fill_floor, clear_radius), indent=2))


@app.command()
def run(video: Optional[Path] = typer.Argument(None, exists=True, dir_okay=False),
        mock_scene: bool = typer.Option(False, "--mock-scene"),
        frames: int = FramesOpt, max_width: int = WidthOpt, backend: str = BackendOpt,
        model_id: Optional[str] = ModelOpt, hfov: float = HfovOpt, fusion: str = FusionOpt,
        scene: str = SceneOpt, max_depth: Optional[float] = MaxDepthOpt,
        theme: str = ThemeOpt, voxel_size: Optional[float] = VoxelOpt,
        studs_per_meter: Optional[float] = SpmOpt, min_points: int = MinPtsOpt,
        out: Optional[Path] = typer.Option(None, "--out", "-o"), rbxlx: bool = RbxlxOpt,
        camera_height: Optional[float] = CamHOpt, fill_floor: Optional[bool] = FillFloorOpt,
        clear_radius: float = ClearOpt, cache_dir: Path = CacheOpt, force: bool = typer.Option(False, "--force")):
    """End-to-end: video (or --mock-scene) -> .rbxlx, reusing cached Stage 1 output."""
    ply = _reconstruct(video, mock_scene, frames, max_width, backend, model_id, hfov, fusion,
                       cache_dir, force, scene, max_depth)
    report = _export(ply, theme, voxel_size, studs_per_meter, min_points, out, rbxlx,
                     camera_height, fill_floor, clear_radius)
    typer.echo(report["path"])


@app.command()
def sanitize(video: Path = typer.Argument(..., exists=True, dir_okay=False),
             out: Optional[Path] = typer.Option(None, "--out", "-o",
                                                help="Default: <name>.clean<ext> next to the input.")):
    """Copy a video without GPS / device / date metadata (no re-encode). Input is untouched."""
    from pipeline.common.privacy import find_sensitive_metadata, sanitize_video

    before = find_sensitive_metadata(video)
    out = out or video.with_name(f"{video.stem}.clean{video.suffix.lower()}")
    sanitize_video(video, out)
    _echo(f"[sanitize] removed: {', '.join(sorted(before)) or 'nothing sensitive found'}")
    typer.echo(out)


@app.command()
def view(html: Path = typer.Argument(..., exists=True, dir_okay=False, help="A viewer .html from export/run."),
         port: int = typer.Option(8765, "--port")):
    """Serve the output folder locally and open the 3D viewer in your browser (Ctrl+C to stop)."""
    import functools
    import http.server
    import webbrowser

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(html.parent.resolve()))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as srv:
        url = f"http://127.0.0.1:{port}/{html.name}"
        _echo(f"[view] {url}  (Ctrl+C to stop)")
        webbrowser.open(url)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass


@app.command()
def themes():
    """List available theme packs."""
    from pipeline.stage2_stylize.theme_engine import list_themes

    for t in list_themes():
        typer.echo(f"{t.name:20s} [{t.status}] {t.display_name}: {len(t.palette)} colors, "
                   f"voxel {t.voxel_size_m} m, {t.studs_per_meter} studs/m")


if __name__ == "__main__":
    app()
