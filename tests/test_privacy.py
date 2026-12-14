import shutil
import subprocess

import cv2
import numpy as np
import pytest

from pipeline.common.privacy import find_sensitive_metadata, sanitize_video

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def test_sanitize_removes_location_and_device_tags(tmp_path):
    raw = tmp_path / "raw.mp4"
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(10):
        vw.write(np.full((48, 64, 3), i * 20, np.uint8))
    vw.release()
    tagged = tmp_path / "tagged.mov"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-c", "copy",
                    "-metadata", "location=+51.4779-000.0015/",
                    "-metadata", "com.apple.quicktime.model=TestPhone",
                    "-metadata", "creation_time=2026-01-01T00:00:00Z", str(tagged)], check=True)
    assert find_sensitive_metadata(tagged)

    clean = sanitize_video(tagged, tmp_path / "clean.mov")
    assert find_sensitive_metadata(clean) == {}
    a, b = cv2.VideoCapture(str(tagged)), cv2.VideoCapture(str(clean))
    assert a.get(cv2.CAP_PROP_FRAME_COUNT) == b.get(cv2.CAP_PROP_FRAME_COUNT)
    assert b"51.4779" not in clean.read_bytes()


def test_sanitize_refuses_to_overwrite_input(tmp_path):
    p = tmp_path / "x.mov"
    p.write_bytes(b"")
    with pytest.raises(ValueError):
        sanitize_video(p, p)
