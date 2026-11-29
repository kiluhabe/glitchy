import importlib
import shutil
import subprocess

from glitchy.detect import DETECTORS, DetectorSpec
from glitchy.errors import DependencyError

_BASE_MODULES = ("numpy", "cv2")
_BINARIES = ("ffmpeg", "ffprobe")
_ENCODERS = {
    "software": ("libx264", "libx265"),
    "videotoolbox": ("h264_videotoolbox", "hevc_videotoolbox"),
}
_MODULE_PACKAGES = {"cv2": "opencv-contrib-python"}


def _ffmpeg_encoders() -> set[str]:
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True
    ).stdout
    return {line.split()[1] for line in out.splitlines() if len(line.split()) > 1}


def check_dependencies(spec: DetectorSpec, encoder: str = "software") -> None:
    missing: list[str] = []

    for module in _BASE_MODULES + DETECTORS[spec.name].required_modules:
        try:
            importlib.import_module(module)
        except Exception:
            package = _MODULE_PACKAGES.get(module, module)
            missing.append(f"python package '{package}' (run: uv sync)")

    found = {b for b in _BINARIES if shutil.which(b)}
    for binary in _BINARIES:
        if binary not in found:
            missing.append(f"'{binary}' not found on PATH (run: brew install ffmpeg)")

    if "ffmpeg" in found:
        encoders = _ffmpeg_encoders()
        for name in _ENCODERS[encoder]:
            if name not in encoders:
                missing.append(f"ffmpeg encoder '{name}' (install an ffmpeg built with it)")

    if not spec.model.is_file():
        missing.append(f"model file for detector '{spec.name}': {spec.model} (download it: see README)")

    if missing:
        lines = "\n".join(f"  - {m}" for m in missing)
        raise DependencyError(f"missing dependencies:\n{lines}")
