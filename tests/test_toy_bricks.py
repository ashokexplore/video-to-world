"""Toy-brick video: per-frame renderer and the ffmpeg round trip (same frames, same audio)."""

import shutil
import subprocess

import numpy as np
import pytest

from pipeline.video_style.toy_bricks import BrickStyle, ToyBrickRenderer, stylize_video

PAL = np.array([[200, 30, 30], [30, 30, 200], [240, 240, 240]], np.uint8)


def test_bricks_use_palette_and_shape():
    frame = np.zeros((90, 160, 3), np.uint8)
    frame[:, :80] = (190, 40, 40)
    frame[:, 80:] = (40, 40, 190)
    r = ToyBrickRenderer(160, 90, BrickStyle(bricks_across=16, palette=PAL, smoothing=0))
    b = r.bricks(frame)
    assert b.shape == (9, 16, 3)
    assert (b[:, :8] == PAL[0]).all() and (b[:, 8:] == PAL[1]).all()
    out = r.render(frame)
    assert out.shape == (90, 160, 3) and out.dtype == np.uint8


def test_hysteresis_keeps_brick_colour_steady():
    r = ToyBrickRenderer(40, 40, BrickStyle(bricks_across=4, palette=PAL, smoothing=0,
                                            hysteresis_lab=30))
    a = np.full((40, 40, 3), (200, 30, 30), np.uint8)
    first = r.bricks(a).copy()
    # A colour slightly toward blue would snap to blue without hysteresis; it stays red.
    b = np.full((40, 40, 3), (120, 30, 110), np.uint8)
    assert (r.bricks(b) == first).all()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_video_round_trip_keeps_frames_and_audio(tmp_path):
    src = tmp_path / "in.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=10:duration=1",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(src)], check=True)
    dst = tmp_path / "out.mp4"
    res = stylize_video(src, dst, BrickStyle(bricks_across=20))
    assert res["frames"] == 10 and res["audio"]

    def audio_md5(p):
        return subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-map", "0:a", "-c", "copy",
                               "-f", "md5", "-"], capture_output=True, text=True).stdout

    assert audio_md5(src) == audio_md5(dst)
    with pytest.raises(ValueError):
        stylize_video(src, src)
