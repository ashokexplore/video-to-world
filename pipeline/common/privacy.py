"""Strip location and other identifying metadata from videos before use or sharing.

Phone videos carry GPS (e.g. Apple ``com.apple.quicktime.location.ISO6709``), device
make/model, capture dates and extra timed-metadata tracks. ``sanitize_video`` rewrites
the file with only the picture and sound streams (stream copy: no re-encode, no quality
loss) and drops every metadata tag. Needs the ``ffmpeg``/``ffprobe`` binaries.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

# Tag-name fragments that reveal where/when/with-what a clip was shot.
SENSITIVE_KEYS = ("location", "iso6709", "gps", "make", "model", "software", "creation",
                  "date", "author", "artist", "comment", "encoder", "serial", "lens")


def _require(tool: str) -> str:
    path = shutil.which(tool)
    if not path:
        raise RuntimeError(f"'{tool}' not found; install FFmpeg (macOS: brew install ffmpeg)")
    return path


def find_sensitive_metadata(video: str | Path) -> dict[str, str]:
    """Return sensitive container/stream tags plus a count of extra data tracks."""
    out = subprocess.run(
        [_require("ffprobe"), "-v", "error", "-show_entries",
         "format_tags:stream=codec_type:stream_tags", "-of", "json", str(video)],
        check=True, capture_output=True, text=True).stdout
    info = json.loads(out)
    found: dict[str, str] = {}
    for k, v in (info.get("format", {}).get("tags") or {}).items():
        if any(s in k.lower() for s in SENSITIVE_KEYS):
            found[k] = str(v)
    streams = info.get("streams", [])
    for i, s in enumerate(streams):
        for k, v in (s.get("tags") or {}).items():
            if any(x in k.lower() for x in SENSITIVE_KEYS):
                found[f"stream{i}:{k}"] = str(v)
    extra = sum(1 for s in streams if s.get("codec_type") not in ("video", "audio"))
    if extra:
        found["extra_data_tracks"] = str(extra)
    return found


def sanitize_video(src: str | Path, dst: str | Path) -> Path:
    """Write ``dst`` with only video+audio streams and no metadata. ``src`` is untouched."""
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        raise ValueError("write the clean copy to a different path")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [_require("ffmpeg"), "-v", "error", "-y", "-i", str(src),
           "-map", "0:v:0", "-map", "0:a?", "-c", "copy",
           "-map_metadata", "-1", "-map_metadata:s:v", "-1", "-map_metadata:s:a", "-1",
           "-map_chapters", "-1", "-fflags", "+bitexact",
           "-flags:v", "+bitexact", "-flags:a", "+bitexact"]
    probe = subprocess.run([_require("ffprobe"), "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(src)],
                           check=True, capture_output=True, text=True).stdout.strip()
    if probe == "hevc":
        cmd += ["-tag:v", "hvc1"]          # keeps HEVC playable in QuickTime/Safari
    subprocess.run(cmd + [str(dst)], check=True)
    left = find_sensitive_metadata(dst)
    if left:
        raise RuntimeError(f"metadata still present after sanitizing: {sorted(left)}")
    return dst
