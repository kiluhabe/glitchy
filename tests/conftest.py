import subprocess
from pathlib import Path

import pytest


def _make_video(
    directory: Path,
    name: str,
    codec: str = "h264",
    bit_depth: int = 8,
    hlg: bool = False,
    audio: bool = True,
    rotate: int = 0,
    size: str = "320x240",
    seconds: float = 2,
) -> Path:
    path = directory / name
    raw = directory / f"raw-{name}" if rotate else path
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={size}:r=30:d={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=f=440:d={seconds}"]
    pix_fmt = "yuv420p10le" if bit_depth == 10 else "yuv420p"
    cmd += ["-pix_fmt", pix_fmt]
    if codec == "hevc":
        x265 = ["log-level=error"]
        if hlg:
            x265 += ["colorprim=bt2020", "transfer=arib-std-b67", "colormatrix=bt2020nc"]
        cmd += ["-c:v", "libx265", "-x265-params", ":".join(x265), "-tag:v", "hvc1"]
    else:
        cmd += ["-c:v", "libx264"]
    if hlg:
        cmd += ["-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc"]
    else:
        cmd += ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
    cmd += ["-color_range", "tv"]
    if audio:
        cmd += ["-c:a", "aac", "-shortest"]
    cmd.append(str(raw))
    subprocess.run(cmd, check=True)
    if rotate:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-display_rotation", str(rotate), "-i", str(raw),
             "-c", "copy", str(path)],
            check=True,
        )
        raw.unlink()
    return path


@pytest.fixture
def make_video(tmp_path):
    def make(name: str, **kwargs) -> Path:
        return _make_video(tmp_path, name, **kwargs)

    return make
